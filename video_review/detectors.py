"""CPU inference for the recorded-video review application."""

from __future__ import annotations

from concurrent.futures import wait
from dataclasses import dataclass
from time import perf_counter
import json

import cv2 as cv
import numpy as np
import onnxruntime as ort

from . import MODEL_DIR, PROJECT_ROOT
from .drone_check import DroneCheck, NAME as DRONE_CHECK_NAME

MODEL_MANIFEST = PROJECT_ROOT / "models" / "models.json"
CLASSES = ("Drone", "Car")


def pixel_median(sample):
    """Find both median ranks from uint8 pixel counts."""
    count = sample.size
    # OpenCV returns float32 counts. Stay within their exact integer range.
    if sample.ndim != 2 or sample.dtype != np.uint8 or not 0 < count <= 2**24:
        return float(np.median(sample))
    bins = cv.calcHist([sample], [0], None, [256], [0, 256]).ravel()
    ranks = ((count - 1) // 2, count // 2)
    low, high = bins.cumsum(dtype=np.int64).searchsorted(ranks, side="right")
    return (int(low) + int(high)) / 2


@dataclass(frozen=True)
class Detection:
    label: str
    box: np.ndarray
    score: float
    source: str
    can_start: bool
    spatial_support: bool = False


def iou(a, b):
    intersect = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod() - intersect
    return float(intersect / union) if union > 0 else 0.0


def same_object(a, b):
    if iou(a, b) > .40:
        return True
    # A partial box around a propeller or a clipped tile can sit entirely
    # inside the full box while having little intersection over union.
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    smaller = min((a[2:] - a[:2]).prod(), (b[2:] - b[:2]).prod())
    return bool(smaller > 0 and intersection / smaller > .82)


def is_part_of(part, whole):
    part_size = part[2:] - part[:2]
    whole_size = whole[2:] - whole[:2]
    if part_size[0] > whole_size[0] * .55 or part_size.prod() > whole_size.prod() * .28:
        return False
    intersection = np.maximum(0, np.minimum(part[2:], whole[2:]) - np.maximum(part[:2], whole[:2])).prod()
    return bool(intersection >= .70 * part_size.prod())


def nearby_box(part, whole):
    size = whole[2:] - whole[:2]
    center = (part[2:] + part[:2]) * .5
    return bool(np.all(center >= whole[:2] - size * .15) and
                np.all(center <= whole[2:] + size * .15))


def merge_boxes(detections):
    kept = []
    geometry = {}
    for candidate in sorted(detections, key=lambda d: (d.can_start, d.score), reverse=True):
        left, top, right, bottom = map(float, candidate.box)
        area = (right - left) * (bottom - top)
        group = geometry.setdefault(candidate.label, [])
        duplicate = False
        for x1, y1, x2, y2, previous_area in group:
            width = min(right, x2) - max(left, x1)
            height = min(bottom, y2) - max(top, y1)
            if width <= 0 or height <= 0:
                continue
            intersection = width * height
            if intersection > .40 * (area + previous_area - intersection) or intersection > .82 * min(area, previous_area):
                duplicate = True
                break
        if duplicate:
            continue
        group.append((left, top, right, bottom, area))
        kept.append(candidate)
        if len(kept) == 80:
            break
    return kept


class Detector:
    def __init__(self, spec, threads, model_dir=MODEL_DIR, allow_spinning=True, session_factory=None):
        self.spec = spec
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if not allow_spinning:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        path = model_dir / spec["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Model is missing: {path.name}. Extract the complete package.")
        self.session = (session_factory(path, spec["size"]) if session_factory else
                        ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]))
        self.input = self.session.get_inputs()[0]
        self.height, self.width = spec["size"]
        if spec["format"] == "yolox":
            grids, strides = [], []
            for step in (8,16,32):
                x,y = np.meshgrid(np.arange(self.width//step),np.arange(self.height//step))
                grids.append(np.stack((x,y),axis=-1).reshape(-1,2))
                strides.append(np.full(x.size,step))
            self.grid = np.concatenate(grids).astype(np.float32)
            self.strides = np.concatenate(strides).astype(np.float32)
        for expected, actual in zip((self.height, self.width), self.input.shape[-2:]):
            if isinstance(actual, int) and expected != actual:
                raise ValueError(f"Incorrect input size for {path.name}")

    def infer(self, frame, threshold_factor=1.0, offset=(0, 0)):
        height, width = frame.shape[:2]
        scale = min(self.width / width, self.height / height)
        yolox = self.spec["format"] == "yolox"
        dimension = int if yolox else round
        rw, rh = max(1, dimension(width * scale)), max(1, dimension(height * scale))
        dx, dy = (0,0) if yolox else ((self.width - rw) // 2, (self.height - rh) // 2)
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        resized = cv.resize(frame, (rw, rh), interpolation=cv.INTER_AREA if scale < 1 and not yolox else cv.INTER_LINEAR)
        canvas[dy:dy + rh, dx:dx + rw] = resized
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        if not yolox:
            tensor *= 1 / 255
        output = self.session.run(None, {self.input.name: tensor})[0][0]
        if yolox or self.spec["format"] == "yolo5":
            probs = output[:, 5:] * output[:, 4:5]
        else:
            output = output.T
            probs = output[:, 4:]
        winners = probs.argmax(axis=1)
        result = []
        for key, label in self.spec["classes"].items():
            index = int(key)
            scores = probs[:, index]
            high = self.spec["threshold"] * threshold_factor
            low = max(.025, high * .40)
            indices = np.flatnonzero((winners == index) & (scores >= low))
            indices = indices[np.argsort(scores[indices])[-100:]]
            if not len(indices):
                continue
            xc, yc, bw, bh = output[indices, :4].T
            if yolox:
                step = self.strides[indices]
                xc = (xc+self.grid[indices,0])*step
                yc = (yc+self.grid[indices,1])*step
                bw = np.exp(np.clip(bw,-12,12))*step
                bh = np.exp(np.clip(bh,-12,12))*step
            x1 = np.clip((xc - bw / 2 - dx) / (rw / width), 0, width - 1)
            x2 = np.clip((xc + bw / 2 - dx) / (rw / width), 0, width - 1)
            y1 = np.clip((yc - bh / 2 - dy) / (rh / height), 0, height - 1)
            y2 = np.clip((yc + bh / 2 - dy) / (rh / height), 0, height - 1)
            xywh = np.column_stack((x1, y1, x2 - x1, y2 - y1))
            picked = cv.dnn.NMSBoxes(xywh.tolist(), scores[indices].tolist(), low, .45)
            for entry in np.asarray(picked, dtype=np.int32).reshape(-1):
                if xywh[entry, 2:].min() < 5:
                    continue
                score = float(scores[indices[entry]])
                if label == "Drone" and offset != (0, 0) and x1[entry] < 3 and score < .55:
                    # A proposal cut off at the internal crop seam is unreliable.
                    continue
                if label == "Drone" and (x2[entry] - x1[entry]) > .46 * width and score < .57:
                    continue
                if label == "Drone" and (x2[entry] - x1[entry]) > 5.2 * (y2[entry] - y1[entry]) and score < .45:
                    continue
                box = np.array([x1[entry], y1[entry], x2[entry], y2[entry]], dtype=np.float32)
                box += np.asarray([*offset, *offset], dtype=np.float32)
                result.append(Detection(label, box, score, self.spec["name"], score >= high))
        return result


class DetectionEngine:
    def __init__(self, classes, threads=4, profile="balanced", enhance="auto", model_dir=MODEL_DIR, executor=None,
                 session_factory=None, playback=False):
        cv.setNumThreads(1)
        self.classes = classes
        self.profile = profile
        self.enhance = enhance
        self.executor = executor
        self.specs = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
        if playback:
            self.specs = [dict(spec, **spec.get("playback",{})) for spec in self.specs]
        self.detectors = [Detector(spec, threads, model_dir, allow_spinning=not executor,
                                   session_factory=session_factory) for spec in self.specs
                          if set(spec["classes"].values()) & set(classes) and
                          (profile == "detail" or not spec.get("detail_only"))]
        self.calls = {detector.spec["name"]: [] for detector in self.detectors}
        self.drone_check = DroneCheck(model_dir, threads, allow_spinning=not executor) if "Drone" in classes else None
        if self.drone_check:
            self.calls[DRONE_CHECK_NAME] = []
        self.gray_lut = np.rint(255 * (np.arange(256) / 255) ** .68).astype(np.uint8)
        self.noise_count = 0
        self.dark_count = 0

    def prepare(self, frame, gray):
        if self.enhance == "off":
            return frame
        sample = gray[::2, ::2]
        residual = cv.absdiff(sample, cv.medianBlur(sample, 3))
        noise = pixel_median(residual)
        smooth = self.enhance == "denoise" or (self.enhance == "auto" and noise >= 8)
        if smooth:
            self.noise_count += 1
            sigma = .92 if noise >= 24 else .59
            frame = cv.GaussianBlur(frame, (3, 3), sigma)
        if self.enhance == "auto" and pixel_median(sample) < 52:
            self.dark_count += 1
            frame = cv.LUT(frame, self.gray_lut)
        return frame

    def interval(self, spec, stride):
        base = spec.get("stride", 1) * stride
        return max(1, round(base * (.67 if self.profile == "detail" else 1.0)))

    def detect(self, frame, gray, index, stride, *, tiles=True, minimum_drone_score=0, drone_inference=None,
               selected_classes=None, prepared_frame=None, verification_embeddings=None):
        scheduled = [d for d in self.detectors
                     if (selected_classes is None or any(c in selected_classes for c in d.spec["classes"].values()))
                     and (index == 0 or index % self.interval(d.spec, stride) == 0)]
        if not scheduled:
            return [], set(), []
        prepared = self.prepare(frame,gray) if prepared_frame is None else prepared_frame
        def infer(model):
            started = perf_counter()
            if drone_inference and model.spec["classes"] == {"0": "Drone"}:
                detections = drone_inference(model, prepared)
            else:
                detections = model.infer(prepared)
            if minimum_drone_score:
                detections = [d for d in detections if d.label != "Drone" or d.can_start or d.score >= minimum_drone_score]
            tile_pass = self.profile == "detail" or (
                model.spec["classes"] == {"0": "Drone"} and index % (3 * stride) == 0)
            if tiles and tile_pass and model.spec.get("tiles") and frame.shape[1] >= 1000:
                # Overlap the halves so objects close to the seam appear whole in a crop.
                width = frame.shape[1]
                left_end, right_begin = round(width * .60), round(width * .40)
                detections.extend(model.infer(prepared[:, :left_end], 1.15))
                detections.extend(model.infer(prepared[:, right_begin:], 1.15, (right_begin, 0)))
            self.calls[model.spec["name"]].append((perf_counter() - started) * 1000)
            return detections

        appearance_checked = {}
        if self.executor:
            drone_models = [model for model in scheduled if "Drone" in model.spec["classes"].values()]
            early_model = None
            if not tiles and len(drone_models) == 1 and set(drone_models[0].spec["classes"].values()) == {"Drone"}:
                early_model = drone_models[0]

            def infer_with_appearance(model):
                boxes = merge_boxes(infer(model))
                started = perf_counter()
                result = self.drone_check.reject(frame, boxes, embeddings=verification_embeddings)
                if boxes:
                    self.calls[DRONE_CHECK_NAME].append((perf_counter() - started) * 1000)
                return boxes, {id(box): result.get(i) for i, box in enumerate(boxes)}

            tasks = [self.executor.submit(infer, model) for model in scheduled if model is not early_model]
            verified_early = self.executor.submit(infer_with_appearance, early_model) if early_model else None
            wait(tasks)
            results = [task.result() for task in tasks]
            if verified_early is not None:
                aircraft_boxes, appearance_checked = verified_early.result()
                results.append(aircraft_boxes)
        else:
            results = map(infer, scheduled)
        detections = [d for boxes in results for d in boxes]
        measured = {label for model in scheduled for label in model.spec["classes"].values()}
        merged = merge_boxes(detections)
        vehicles = [d for d in merged if d.label == "Car"]
        aircraft = [d for d in merged if d.label == "Drone"]
        if not aircraft:
            return merged, measured, []
        supported_cars = [d for d in vehicles if d.score >= .32]
        rejected = []
        uncertain = []
        part_conflicts = {}
        started = perf_counter()

        def part_conflict(car):
            key = id(car)
            if key not in part_conflicts:
                part_conflicts[key] = self.drone_check.looks_like_drone_part(frame, car.box,
                                                                           embeddings=verification_embeddings)
            return part_conflicts[key]

        for proposal in aircraft:
            # A rotor can produce a strong car-sized proposal inside the
            # aircraft. Only whole-object matches can veto the drone.
            if any(same_object(proposal.box, car.box) and not is_part_of(car.box, proposal.box) and
                   not (proposal.can_start and part_conflict(car)) for car in supported_cars):
                rejected.append((proposal, "vehicle_detection"))
            else:
                uncertain.append(proposal)
        unresolved = [proposal for proposal in uncertain if id(proposal) not in appearance_checked]
        unresolved_results = self.drone_check.reject(frame, unresolved, embeddings=verification_embeddings)
        appearance_checked.update((id(unresolved[i]), reason) for i, reason in unresolved_results.items())
        appearance = {i: appearance_checked[id(proposal)] for i, proposal in enumerate(uncertain)
                      if appearance_checked.get(id(proposal))}
        verified_aircraft = [proposal for i, proposal in enumerate(uncertain) if i not in appearance]
        verified_vehicles = [car for car in vehicles if not any(
            drone.can_start and (
                (is_part_of(car.box, drone.box) and car.box[2] - car.box[0] < .16 * (drone.box[2] - drone.box[0])) or
                (car.can_start and nearby_box(car.box, drone.box) and part_conflict(car))
            ) for drone in verified_aircraft)]
        if uncertain or part_conflicts:
            self.calls[DRONE_CHECK_NAME].append((perf_counter() - started) * 1000)
        rejected.extend((uncertain[i], reason) for i, reason in appearance.items())
        return verified_vehicles + verified_aircraft, measured, rejected
