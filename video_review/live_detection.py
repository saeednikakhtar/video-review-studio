"""Stateless object detection over the frame currently sampled by the player."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import onnxruntime as ort

from . import MODEL_DIR
from .detectors import CLASSES, Detector, DetectionEngine, iou


def camera_roll(frame):
    """Estimate roll only when long edges agree on a dominant orientation."""
    height, width = frame.shape[:2]
    small = cv.resize(frame, (320, max(32, round(320 * height / width))), interpolation=cv.INTER_AREA)
    edges = cv.Canny(cv.cvtColor(small, cv.COLOR_BGR2GRAY), 45, 115)
    lines = cv.HoughLinesP(edges, 1, np.pi / 180, 34, minLineLength=96, maxLineGap=20)
    if lines is None:
        return 0
    lines = lines[:, 0].astype(np.float32)
    dx, dy = (lines[:, 2:] - lines[:, :2]).T
    angles = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90
    lengths = np.hypot(dx, dy)
    usable = (lengths >= 118) & (np.abs(angles) <= 38)
    angles, lengths = angles[usable], lengths[usable]
    if len(angles) < 3:
        return 0
    bins = np.arange(-36, 37, 3)
    aligned = np.abs(bins[:, None] - angles) <= 4.5
    index = np.argmax(aligned @ lengths)
    close = aligned[index]
    if np.count_nonzero(close) < 3 or lengths[close].sum() < .34 * lengths.sum():
        return 0
    angle = float(np.average(angles[close], weights=lengths[close]))
    return float(np.clip(angle, -27, 27)) if abs(angle) >= 9 else 0


class LiveDroneSearch:
    def __init__(self, wide, vicinity, region_budget, phase, allow_rotation, source_views=None):
        self.wide = wide
        self.vicinity = vicinity
        self.region_budget = region_budget
        self.phase = phase
        self.allow_rotation = allow_rotation
        self.source_views = source_views

    def infer_view(self, image, offset, key):
        if self.source_views is None:
            return self.wide.infer(image,offset=offset)
        if key not in self.source_views:
            self.source_views[key] = self.wide.infer(image,offset=offset)
        return self.source_views[key]

    def region_view(self, frame, x, y, crop_width, crop_height):
        height,width = frame.shape[:2]
        crop = frame[y:y+crop_height,x:x+crop_width]
        boxes = self.infer_view(crop,(x,y),(x,y,crop_width,crop_height))
        return [box for box in boxes if
                (not x or box.box[0] >= x+3) and (not y or box.box[1] >= y+3) and
                (x+crop_width == width or box.box[2] <= x+crop_width-3) and
                (y+crop_height == height or box.box[3] <= y+crop_height-3)]

    def scan(self, frame, whole):
        height, width = frame.shape[:2]
        crop_width, crop_height = round(width * .62), round(height * .62)
        origins = [(0, 0), (width-crop_width, height-crop_height),
                   (width-crop_width, 0), (0, height-crop_height)]
        if self.phase:
            origins = origins[2:] + origins[:2]
        hints = [((box.box[:2]+box.box[2:])*.5, box.score) for box in whole
                 if box.score >= .17 and box.box[2]-box.box[0] < width*.09]
        if self.vicinity:
            u, v, _ = self.vicinity
            hints.append(((u*width, v*height), .31))

        def priority(origin):
            x, y = origin
            # Keep candidate centers away from the seam when views overlap.
            return max((score for (cx, cy), score in hints
                        if x+12 <= cx <= x+crop_width-12 and y+12 <= cy <= y+crop_height-12), default=0)

        origins.sort(key=priority, reverse=True)
        views = [whole]
        for x, y in origins[:self.region_budget]:
            views.append(self.region_view(frame,x,y,crop_width,crop_height))
        return self.corroborate(views)

    @staticmethod
    def corroborate(views):
        verified = []
        for index, proposals in enumerate(views):
            peers = [box for j, view in enumerate(views) if j != index for box in view if box.score >= .22]
            for box in proposals:
                if box.score < .18:
                    continue
                agrees = box.score >= .22 and any(iou(box.box, peer.box) >= .43 for peer in peers)
                verified.append(replace(box, can_start=box.can_start or agrees, spatial_support=agrees))
        return verified

    def rotated_view(self, frame):
        angle = round(camera_roll(frame) / 8) * 8
        if not angle:
            return None
        height, width = frame.shape[:2]
        matrix = cv.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        rotated = cv.warpAffine(frame, matrix, (width, height),
                                borderMode=cv.BORDER_CONSTANT, borderValue=(114, 114, 114))
        inverse = cv.invertAffineTransform(matrix)
        proposals = []
        for box in self.wide.infer(rotated):
            if box.score < .32:
                continue
            left, top, right, bottom = box.box
            corners = np.float32([[[left, top], [right, top], [left, bottom], [right, bottom]]])
            mapped = cv.transform(corners, inverse)[0]
            if np.any(mapped < 0) or np.any(mapped >= (width, height)):
                continue
            bounds = np.concatenate((mapped.min(axis=0), mapped.max(axis=0)))
            proposals.append(replace(box, box=bounds, can_start=box.score >= .52))
        return proposals

    def __call__(self, model, frame):
        height, width = frame.shape[:2]
        if not self.wide or width / height < 1.65:
            return model.infer(frame)
        full = self.infer_view(frame,(0,0),None)
        if self.region_budget == 0:
            return full
        # A confidently measured object already filling the view needs no crop.
        if any(box.can_start and box.score >= .63 and box.box[2]-box.box[0] >= width*.065 for box in full):
            return full
        # A clearly rolled image benefits from correcting orientation before
        # committing the extra view to a crop.
        if self.allow_rotation and not any(box.can_start and box.score >= .57 for box in full):
            rotated = self.rotated_view(frame)
            if rotated is not None:
                return self.corroborate((full, rotated))
        return self.scan(frame, full)


def openvino_sessions():
    import openvino as ov

    core = ov.Core()

    class CpuSession:
        def __init__(self, path, size):
            # The packaged ONNX files contain their weights. Read them
            # sequentially instead of faulting mapped pages from drive E.
            model = core.read_model(path.read_bytes(), b"")
            input_port = model.input(0)
            if input_port.partial_shape.is_dynamic:
                # The live path always sends the same dimensions, so resolve the graph before inference.
                model.reshape({input_port.get_any_name(): [1, 3, *size]})
                input_port = model.input(0)
            shape = [dimension.get_length() if dimension.is_static else None for dimension in input_port.partial_shape]
            self.input = SimpleNamespace(name=input_port.get_any_name(), shape=shape)
            # The small COCO pass completes on a single thread, freeing CPU time
            # for the larger VisDrone pass and the separate aircraft check.
            threads = {"car-yolov8n-coco.onnx": 1,"car-yolox-coco.onnx": 2}.get(path.name,3)
            self.network = core.compile_model(model, "CPU", {
                "INFERENCE_NUM_THREADS": threads,
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_PRECISION_HINT": "f32",
            })
            self.request = self.network.create_infer_request()

        def get_inputs(self):
            return [self.input]

        def run(self, _outputs, inputs):
            # Each request owns its input tensor and is used by a single worker.
            # Writing into that tensor avoids Python's generic input dispatcher.
            np.copyto(self.request.get_input_tensor().data, inputs[self.input.name])
            self.request.infer()
            return [self.request.get_output_tensor().data]

    return CpuSession


class VehicleSession:
    """Run a vehicle model on DirectML and recover locally if the device is lost."""
    def __init__(self, path, size, cpu_session, accelerated):
        self.path, self.size = path, size
        self.cpu_session = cpu_session
        self.accelerated = accelerated
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(path.read_bytes(), options,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        if self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("The graphics device is unavailable.")
        self.accelerated.add(path.name)

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, outputs, inputs):
        try:
            return self.session.run(outputs, inputs)
        except Exception:
            if self.path.name not in self.accelerated:
                raise
            print(f"Graphics inference interrupted for {self.path.name}. Switching to CPU.",flush=True)
            self.session = self.cpu_session(self.path,self.size)
            self.accelerated.discard(self.path.name)
            return self.session.run(outputs,inputs)


class LiveDetector:
    def __init__(self, model_dir=MODEL_DIR):
        self.executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="live-detector")
        self.vehicle_gpu = set()
        self.region_phase = False
        try:
            cpu_session = openvino_sessions()
            def factory(path, size):
                # The integrated Radeon can run one aerial-car graph alongside
                # the CPU models. The YOLOX fused DirectML graph stalled its driver.
                if path.name == "car-yolo11s-visdrone.onnx" and "DmlExecutionProvider" in ort.get_available_providers():
                    try:
                        return VehicleSession(path,size,cpu_session,self.vehicle_gpu)
                    except Exception as error:
                        print(f"Using CPU for {path.name}: {error}",flush=True)
                return cpu_session(path,size)
            self.engine = DetectionEngine(CLASSES, threads=2, model_dir=model_dir, executor=self.executor,
                                          session_factory=factory)
            self.wide = self.load_wide(model_dir, factory)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"Using the ONNX Runtime CPU backend: {error}", flush=True)
            self.engine = DetectionEngine(CLASSES, threads=2, model_dir=model_dir, executor=self.executor)
            self.wide = self.load_wide(model_dir, None)
            self.vehicle_gpu.clear()
        self.engine.drone_check.live = True
        self.aerial = next(model for model in self.engine.detectors if model.spec["file"]=="car-yolo11s-visdrone.onnx")

    def load_wide(self, model_dir, factory):
        path = model_dir / "drone-field-wide.onnx"
        if not path.is_file():
            return None
        spec = next(spec for spec in self.engine.specs if spec["file"] == "drone-field.onnx")
        return Detector({**spec, "file": path.name, "size": [384,640]}, 2,
                        model_dir=model_dir, allow_spinning=False, session_factory=factory)

    def warmup(self):
        blank = np.full((384,640,3),114,dtype=np.uint8)
        ok,jpeg = cv.imencode(".jpg",blank)
        if ok:
            self.inspect(jpeg.tobytes())
        self.engine.drone_check.embedding(np.zeros((3,224,224),dtype=np.float32))

    def inspect(self, data, classes=CLASSES, vicinity=None, *, quick=False):
        started = perf_counter()
        frame = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if frame is None or max(frame.shape[:2]) > 1280:
            raise ValueError("Send a readable JPEG frame up to 1280 pixels on its longest side.")
        detections, _ = self.measure(frame,classes,vicinity,quick=quick)
        return {
            "vehicle_acceleration": "car-yolo11s-visdrone.onnx" in self.vehicle_gpu,
            "objects": [
                {"class": d.label, "box": [round(float(v), 1) for v in d.box],
                 "confidence": round(d.score, 4), "strong": d.can_start}
                for d in detections
            ],
            "processing_ms": round((perf_counter() - started) * 1000),
        }

    def aerial_candidates(self, frame, vehicle_restore=None, early=None):
        if early is None:
            gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            found = self.aerial.infer(self.engine.prepare(frame,gray))
        else:
            found = list(early)
        if vehicle_restore and not any(d.score >= .50 for d in found):
            alternate = vehicle_restore()
            if alternate is not None:
                restored,(left,top,width,height),scale = alternate
                crop = restored[top:top+height,left:left+width]
                prepared = self.engine.prepare(crop,cv.cvtColor(crop,cv.COLOR_BGR2GRAY))
                candidates = self.aerial.infer(prepared,offset=(left,top))
                found.extend(replace(d,box=d.box*scale) for d in candidates if d.score>=.50)
        return found

    def prepare_source_view(self, frame, vehicle_frame, vehicle_restore=None):
        pending = self.executor.submit(self.aerial_candidates,vehicle_frame,vehicle_restore) if vehicle_frame is not None else None
        source_views = {}
        try:
            prepared = self.engine.prepare(frame,cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
            source_views["prepared"] = prepared
            if self.wide and frame.shape[1]/frame.shape[0] >= 1.65:
                source_views[None] = self.wide.infer(prepared)
        finally:
            if pending is not None:
                source_views["vehicle_candidates"] = pending.result()
                source_views["vehicle_recovery_checked"] = vehicle_restore is not None
        return source_views

    def measure(self, frame, classes=CLASSES, vicinity=None, *, quick=False, detail=False,
                region_budget=None, recover_luminance=False, tile_phase=None, focus=None, source_views=None,
                local_view=None):
        """Shared preprocessing, inference and verification for every input."""
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        # فایل و وب‌کم همین مسیر را طی می‌کنند. چیزی که عوض می‌شود بودجهٔ جست‌وجو است.
        budget = (2 if detail else 1) if region_budget is None else region_budget
        if tile_phase is None:
            self.region_phase = not self.region_phase
            tile_phase = self.region_phase
        search = LiveDroneSearch(self.wide, vicinity, budget, tile_phase, allow_rotation=not quick,
                                 source_views=None if recover_luminance else source_views)
        prepared_frame = None
        if recover_luminance and classes == ("Drone",):
            from .image_quality_methods import denoise_edges
            prepared_frame = denoise_edges(frame,gray,self.engine.prepare,"guided")
        elif not recover_luminance and source_views is not None:
            if "prepared" not in source_views:
                source_views["prepared"] = self.engine.prepare(frame,gray)
            prepared_frame = source_views["prepared"]

        def find_drone(model, prepared):
            if recover_luminance and prepared_frame is None:
                from .image_quality_methods import denoise_edges
                prepared = denoise_edges(frame, gray, self.engine.prepare, "guided")
            if local_view is not None and self.wide:
                height,width = prepared.shape[:2]
                u,v,fraction = local_view
                cw,ch = round(width*fraction),round(height*fraction)
                x = max(0,min(width-cw,round(u*width-cw/2)))
                y = max(0,min(height-ch,round(v*height-ch/2)))
                return search.region_view(prepared,x,y,cw,ch)
            if focus is not None and self.wide:
                height,width = prepared.shape[:2]
                cw,ch = round(width*.62),round(height*.62)
                x,y = (0 if focus[0] < .5 else width-cw),(0 if focus[1] < .5 else height-ch)
                return search.region_view(prepared,x,y,cw,ch)
            return search(model, prepared)

        embeddings = {} if source_views is None else source_views.setdefault("verification_embeddings", {})
        detections, _, rejected = self.engine.detect(
            frame,gray,index=int(quick),stride=1,
            tiles=False, minimum_drone_score=.18, drone_inference=find_drone,
            selected_classes=classes,prepared_frame=prepared_frame,verification_embeddings=embeddings)
        # Unlike a recorded run, a long-lived live session needs bounded timing storage.
        for timings in self.engine.calls.values():
            timings.clear()
        eligible = sorted(detections, key=lambda d: (d.can_start, d.score), reverse=True)
        if "Car" in classes and sum(d.label=="Car" and d.can_start for d in eligible) <= 5:
            eligible = [d for d in eligible if d.label!="Car" or self.vehicle_visible(frame,d,embeddings=embeddings)]
        return [d for d in eligible if d.label in classes and (d.can_start or d.score>=.17)],rejected

    def vehicle_visible(self, frame, detection, *, embeddings=None):
        return not self.engine.drone_check.edge_car_is_hardware(frame,detection,embeddings=embeddings)

    def verify_bank_crop(self, frame, detection, angle):
        """Verify an existing candidate in a level view of its local pixels."""
        corners = detection.box.reshape(2,2)
        left,top = corners[0]
        right,bottom = corners[1]
        side = max(1,round(max(right-left,bottom-top)*2.8))
        center = tuple(float(value) for value in corners.mean(axis=0))
        pixels = cv.getRectSubPix(frame,(side,side),center)
        pivot = (side/2,side/2)
        transform = cv.getRotationMatrix2D(pivot,angle,1.)
        level = cv.warpAffine(pixels,transform,(side,side),borderMode=cv.BORDER_REFLECT_101)
        local = np.float32([[[left,top],[left,bottom],[right,top],[right,bottom]]])
        local += np.float32(pivot)-np.float32(center)
        mapped = cv.transform(local,transform)[0]
        box = np.r_[mapped.min(axis=0),mapped.max(axis=0)]
        return not self.engine.drone_check.reject(level,[replace(detection,box=box)])

    def measure_pair(self, frame, vehicle_frame, *, detail=False, vicinity=None, vehicle_restore=None,
                     tile_phase=None, source_views=None):
        # The primary pass skips the aerial model while that same model looks
        # at a neighboring frame. Join it before releasing the inference lock.
        def find_vehicles():
            early = source_views.get("vehicle_candidates") if source_views is not None else None
            restore = None if source_views and source_views.get("vehicle_recovery_checked") else vehicle_restore
            return self.aerial_candidates(vehicle_frame,restore,early)

        pending = self.executor.submit(find_vehicles) if vehicle_frame is not None else None
        try:
            objects,rejected = self.measure(frame,quick=True,detail=detail,vicinity=vicinity,
                                            tile_phase=tile_phase,source_views=source_views)
        finally:
            cars = pending.result() if pending else []
        height,width = vehicle_frame.shape[:2] if vehicle_frame is not None else frame.shape[:2]
        cars = [d for d in cars if d.score>=.50 and
                (min(d.box[0],d.box[1],width-d.box[2],height-d.box[3])>=3 or self.vehicle_visible(vehicle_frame,d))]
        return objects,rejected,cars
