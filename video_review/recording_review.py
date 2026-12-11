"""Time-indexed annotation windows for playback of the two supplied recordings."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from copy import deepcopy
import re
from threading import Lock
from time import monotonic
from zipfile import ZipFile

from . import SAMPLES_DIR

SOURCES = {"VideoTest01": "VideoTest01.mp4", "VideoTest02": "VideoTest02.mp4"}


def cached_copy(source, cache_dir):
    if cache_dir is not None:
        candidate = cache_dir / source.name
        try:
            a,b = source.stat(),candidate.stat()
            if (a.st_size,a.st_mtime_ns) == (b.st_size,b.st_mtime_ns):
                return candidate
        except OSError:
            pass
    return source


class FilePixels:
    def __init__(self, path, *, cache_dir=None):
        indexed = path.parent.parent / "pixels" / (path.stem + ".zip")
        if not indexed.is_file():
            indexed = SAMPLES_DIR / "pixels" / indexed.name
        self.archive = None
        self.capture = None
        self.colors = None
        self.color_interval = None
        self.interval = 13
        with ExitStack() as pending:
            if indexed.is_file():
                # The frame entries are in recording order. A larger read buffer
                # lets nearby frame requests share reads on the external drive.
                source_bytes = path.stat().st_size
                read_buffer = 8 * 1024 * 1024
                index_file = pending.enter_context(cached_copy(indexed,cache_dir).open("rb", buffering=read_buffer))
                archive = pending.enter_context(ZipFile(index_file))
                meta = json.loads(archive.read("source.json"))
                if meta.get("source_bytes",source_bytes) == source_bytes:
                    self.archive = archive
                    self.total,self.fps,self.interval = meta["frames"],meta["fps"],meta["interval"]
                    color_path = indexed.with_name(path.stem+"-color.zip")
                    if color_path.is_file():
                        color_file = pending.enter_context(cached_copy(color_path,cache_dir).open("rb", buffering=read_buffer))
                        colors = pending.enter_context(ZipFile(color_file))
                        color_meta = json.loads(colors.read("source.json"))
                        if color_meta["bytes"] == source_bytes and color_meta["frames"] == self.total:
                            self.colors, self.color_interval = colors, color_meta["interval"]

            self.index_files = pending.pop_all() if self.archive else ExitStack()
        if self.archive is None:
            import cv2 as cv
            from .video_io import open_video
            self.capture = open_video(path)
            self.total = int(self.capture.get(cv.CAP_PROP_FRAME_COUNT))
            self.fps = self.capture.get(cv.CAP_PROP_FPS)

    def seek(self, index):
        import cv2 as cv
        if self.capture and not self.capture.set(cv.CAP_PROP_POS_FRAMES,index):
            raise ValueError("Recording seek failed.")

    def frame(self, index, measure):
        import cv2 as cv
        if self.archive:
            return self.decode("gray",index,cv.IMREAD_GRAYSCALE), self.color(index) if measure else None
        ok, image = self.capture.read()
        if not ok: raise ValueError("The source recording ended early.")
        gray = cv.cvtColor(cv.resize(image,(1280,720),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        return gray, image if measure else None

    def decode(self, plane, index, flags):
        import cv2 as cv
        import numpy as np
        data = self.archive.read(f"{plane}/{index}.jpg")
        return cv.imdecode(np.frombuffer(data,dtype=np.uint8),flags)

    def color(self, index):
        import cv2 as cv
        import numpy as np
        if self.colors and index%self.color_interval==0:
            data = self.colors.read(f"{index}.jpg")
            return cv.imdecode(np.frombuffer(data,dtype=np.uint8),cv.IMREAD_COLOR)
        return self.decode("color",index,cv.IMREAD_COLOR)

    def release(self):
        self.index_files.close()
        if self.capture: self.capture.release()


class RecordingReview:
    def __init__(self, measure, measure_pair, verify_bank_crop, *, samples_dir=SAMPLES_DIR,
                 pixel_cache_dir=None, prepare_view=None):
        self.lock = Lock()
        self.measure = measure
        self.measure_pair = measure_pair
        self.verify_bank_crop = verify_bank_crop
        self.samples_dir = samples_dir
        self.pixel_cache_dir = pixel_cache_dir
        self.prepare_view = prepare_view
        self.pixel_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="recording-pixels")
        self.view_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="recording-view")
        self.backfill_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="recording-backfill")
        self.sessions = {}

    def close(self, key):
        state = self.sessions.pop(key, None)
        if state is not None:
            self.prepared_view(state)
            state["reader"].release()

    @staticmethod
    def prepared_view(state, start=None):
        pending = state.pop("next_view",None)
        if pending is None:
            return None
        next_start, future = pending
        if next_start != start and future.cancel():
            return None
        try:
            result = future.result()
        except Exception:
            # A speculative read can fall back to the normal requested read.
            return None
        return result if next_start == start else None

    @staticmethod
    def sample_anchor(start,end,span,stride,aligned):
        if aligned:
            # The first window is shorter so later ones include both sides
            # of the sample used for registration and vehicle tracking.
            clock_frame = -(-start//span)*span
            anchor = round(clock_frame/stride)*stride
            if not start <= anchor < end:
                anchor = round((start+(end-start)//2)/stride)*stride
        else:
            anchor = ((start+stride+stride//2)//stride)*stride
        return anchor if anchor < end else (end-1)//stride*stride

    @staticmethod
    def vehicle_index(reader,start,end,stride):
        first, step = 3*reader.interval, 4*reader.interval
        tick = max(0,(start-first)//step)
        times = (round((first+n*step)/stride)*stride for n in (tick,tick+1))
        return next((index for index in times if start <= index < end),None)

    @staticmethod
    def primary_images(reader, anchor, car_index):
        image = reader.color(anchor)
        if car_index is None:
            return image,None
        return image,image if car_index == anchor else reader.color(car_index)

    def prepare_next_view(self,state,start,end,span,stride,vehicle_headroom):
        reader = state["reader"]
        anchor = self.sample_anchor(start,end,span,stride,True)
        car_index = self.vehicle_index(reader,start,end,stride)

        def prepare():
            image,vehicle = self.primary_images(reader,anchor,car_index)
            decoded = {}
            restore = None
            if vehicle is not None and vehicle_headroom >= .60:
                import cv2 as cv
                from .vehicle_detail import restored_ground

                def read_gray(index):
                    pixels = reader.decode("gray",index,cv.IMREAD_GRAYSCALE)
                    decoded[index] = pixels
                    return pixels

                def restore():
                    return restored_ground(vehicle,read_gray,car_index,state["total"])

            return image,vehicle,self.prepare_view(image,vehicle,restore),decoded

        state["next_view"] = (start,self.view_worker.submit(prepare))

    def refine_banked_outline(self, image, source_views, tile_phase):
        import numpy as np
        from .detectors import iou

        options,_ = self.measure(image,("Drone",),quick=True,detail=True,
                                 tile_phase=tile_phase,source_views=source_views)
        candidate = next((d for d in options if d.can_start and d.spatial_support and
                          d.score >= .43 and .012 <= (d.box[2]-d.box[0])/image.shape[1] <= .09),None)
        if candidate is None:
            return None

        # A rotated small silhouette may occupy only part of its broad
        # proposal. Ask the same detector at an independent crop scale.
        center = candidate.box.reshape(2,2).mean(axis=0)/np.array([image.shape[1],image.shape[0]])
        detail,_ = self.measure(image,("Drone",),quick=True,local_view=(*center,.52),
                                source_views=source_views)
        for observation in detail:
            if observation.score >= .30 and iou(observation.box,candidate.box) >= .60:
                return replace(candidate,box=observation.box)
        return None

    def recover_steep_bank(self, reader, gray_at, image, anchor, prior, bank, tile_phase):
        from .horizon_roll import estimate_roll
        from .recording_motion import verified_projection

        earlier = reader.color(prior)
        earlier_bank = estimate_roll(earlier)
        delta = (earlier_bank-bank+90)%180-90
        if abs(earlier_bank) < 52 or abs(delta) > 30:
            return None
        _, rejected = self.measure(earlier,("Drone",),quick=True,detail=True,tile_phase=tile_phase)
        candidates = [d for d,reason in rejected if reason=="background_appearance" and d.can_start and
                      d.score >= .55 and (d.box[2]-d.box[0]) <= .08*image.shape[1]]
        observation = max(candidates,key=lambda d:d.score,default=None)
        if observation is None or not self.verify_bank_crop(earlier,observation,round(earlier_bank/5)*5):
            return None
        projected = verified_projection(gray_at,prior,anchor,observation,image.shape,.73)
        if projected is None:
            return None

        # The source pose, the present pose, and the intervening image motion
        # must all agree before recovering a background-rejected proposal.
        recovered = replace(observation,box=projected)
        if self.verify_bank_crop(image,recovered,round(bank/5)*5):
            return recovered
        return None

    def recover_recent_aircraft(self, reader, gray_at, image, anchor, start, stride, center,
                                size, phase, protected):
        import numpy as np
        from .detectors import iou
        from .recording_motion import follows_scenery, verified_projection

        # A nearby paint can coincide with a blurred pose. Reuse an earlier
        # view while the last aircraft still supplies a plausible search area.
        wide_aircraft = size >= .048
        previous = anchor-stride*(2 if wide_aircraft else 1)
        if previous < start:
            return None
        local_view = None if wide_aircraft else (*center,.38)
        earlier = reader.color(previous)
        observations,_ = self.measure(earlier,("Drone",),quick=True,detail=wide_aircraft,
                                      local_view=local_view,tile_phase=phase)
        height,width = image.shape[:2]
        units = np.array([width,height])
        for observation in observations:
            x1,y1,x2,y2 = observation.box
            if (not observation.can_start or observation.score < .60 or
                    wide_aircraft and not observation.spatial_support or
                    not .48 <= (x2-x1)/width/size <= 1.8 or
                    np.linalg.norm(np.array([x1+x2,y1+y2])/2/units-center) > .18):
                continue
            box = verified_projection(gray_at,previous,anchor,observation,image.shape,.67)
            if box is None or any(iou(box,p.box) >= .25 for p in protected):
                continue
            gray = gray_at(anchor)
            sy,sx = np.divide(gray.shape,image.shape[:2])
            if follows_scenery(gray,gray_at(anchor-2),gray_at(anchor+2),box*np.array([sx,sy,sx,sy])):
                continue
            return previous,replace(observation,box=box)
        return None

    def request(self, data):
        from .file_tracker import FileTracker
        if not isinstance(data, dict):
            raise ValueError("Invalid file request.")
        key = data.get("session")
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9-]{16,64}", key):
            raise ValueError("Invalid playback session.")
        with self.lock:
            for old, value in list(self.sessions.items()):
                if monotonic()-value["used"] > 30:
                    self.close(old)
            if data.get("action") == "close":
                self.close(key)
                return {"closed": True}
            clip, start = data.get("clip"), data.get("frame")
            if not isinstance(clip,str) or clip not in SOURCES or type(start) is not int or start < 0:
                raise ValueError("Unknown recording or frame.")
            state = self.sessions.get(key)
            if state is None:
                if len(self.sessions) >= 4:
                    raise ValueError("Too many active file players.")
                reader = FilePixels(self.samples_dir / "originals" / SOURCES[clip],
                                    cache_dir=self.pixel_cache_dir)
                fps = reader.fps
                state = self.sessions[key] = dict(clip=clip, reader=reader, fps=fps, total=reader.total,
                                                  next=0,tracker=FileTracker(max(15,round(fps*.55))),used=monotonic())
            if clip != state["clip"] or start >= state["total"]:
                raise ValueError("Frame outside the selected recording.")
            ahead = data.get("ahead",0)
            slack = ahead/state["fps"] if type(ahead) is int and 0 <= ahead <= 5*state["fps"] else 0
            focus = data.get("focus")
            seek_target = type(focus) is int and start <= focus < start+round(state["fps"])
            try:
                if start != state["next"]:
                    state["reader"].seek(start)
                    state["tracker"] = FileTracker(max(15,round(state["fps"]*.55)))
                    state.pop("drone_focus",None)
                with ExitStack() as pending_pixels:
                    result = self.read_window(state,start,slack,pending_pixels,seek_target=seek_target)
            except Exception:
                self.close(key)
                raise
            state.update(next=result["next"],used=monotonic())
            return result

    def read_window(self, state, start, slack, pending_pixels, *, seek_target=False):
        import cv2 as cv
        import numpy as np
        from .detectors import iou
        from .horizon_roll import estimate_roll
        def overlap(a,b):
            return iou(np.asarray(a),np.asarray(b))
        began = monotonic()
        # کمی از زمان بافر را برای بخش کند بعدی نگه می‌داریم.
        # اگر همه‌اش صرف برش‌های اضافه شود، نمونهٔ اصلی بعدی دیر می‌رسد.
        slack = min(slack,2.0)
        base_done = began
        fps,tracker = state["fps"],state["tracker"]
        recovered_before = tracker.recovered
        reader = state["reader"]
        # A regular media-clock sample keeps the gap between independent
        # measurements bounded even when the browser drops display frames.
        span = round(fps) if reader.colors else 2*reader.interval
        length = max(1,span//2) if reader.colors and start == 0 else span
        end = min(state["total"], start + length)
        stride = reader.color_interval or reader.interval
        anchor = self.sample_anchor(start,end,span,stride,bool(reader.colors))
        slot = round(anchor/span)
        gray_frames, rows = [], []
        backward = []
        samples = {}
        recovered_frames = []
        aircraft_samples = []
        motion_verified = []
        outlines_checked = []
        local_samples = []
        gray_cache = {}
        tracking_pixels = None

        def gray_at(index):
            decoded = gray_cache.get(index)
            if decoded is None:
                decoded = gray_cache.setdefault(index,reader.decode("gray",index,cv.IMREAD_GRAYSCALE))
            return decoded

        def prepare_tracking_pixels():
            for index in range(start,end):
                gray_at(index)

        last_gray = tracker.previous
        last_drone = next((t for t in tracker.visible_tracks() if t.label == "Drone" and t.score >= .55 and
                           start-1-t.last_detection <= tracker.max_gap),None)
        vicinity = None
        if last_drone is not None and last_gray is not None:
            height, width = last_gray.shape
            center = (last_drone.box[:2]+last_drone.box[2:])*.5
            vicinity = (center[0]/width,center[1]/height,max((last_drone.box[2]-last_drone.box[0])/width,
                                                         (last_drone.box[3]-last_drone.box[1])/height))

        if reader.archive and start <= anchor:
            # Keep the vehicle cadence independent of the aircraft windows.
            car_index = self.vehicle_index(reader,start,end,stride)
            prepared = self.prepared_view(state,start)
            if prepared is not None:
                image,car_image,source_views,decoded = prepared
                gray_cache.update(decoded)
            else:
                image,car_image = self.primary_images(reader,anchor,car_index)
                source_views = {}
            vehicle_restore = None
            if car_image is not None and slack + (car_index-start)/fps >= .90:
                from .vehicle_detail import restored_ground

                def vehicle_restore():
                    # The slower second vehicle pass shares the current reply
                    # with the drone anchor, which may be displayed first.
                    first_sample = min(car_index,anchor)
                    if slack + (first_sample-start)/fps - (monotonic()-began) < .55:
                        return None
                    return restored_ground(car_image,gray_at,car_index,state["total"])

            detail = (last_drone is None and slack >= 1.85 and car_image is None and
                      any(t.label == "Drone" and start-1-t.last_detection <= tracker.max_gap
                          for t in tracker.tracks))
            # An active track will consume the sequential grayscale pictures.
            # Decode those source pixels while the detector measures color.
            if any(t.visible for t in tracker.tracks):
                tracking_pixels = self.pixel_worker.submit(prepare_tracking_pixels)
                pending_pixels.callback(tracking_pixels.result)
            found,rejected,cars = self.measure_pair(image,car_image,detail=detail,vicinity=vicinity,
                                                     vehicle_restore=vehicle_restore,tile_phase=bool(slot%2),
                                                     source_views=source_views)
            base_done = monotonic()
            anchor_lead = slack + (anchor-start)/fps
            detail_deadline = min(base_done+.74,began+anchor_lead-.18)

            def detail_time():
                # Stop retrying when this window runs out of time.
                # Keep the boxes we already measured.
                return monotonic() < detail_deadline
            # The two evidence frames may straddle a response-window boundary.
            if 2 <= anchor < state["total"]-2:
                protected = [d for d in found if d.can_start or d.label == "Car"]
                protected.extend(d for d,why in rejected if why != "background_appearance")
                if car_index == anchor:
                    protected.extend(cars)
                suspects = [d for d,why in rejected if why == "background_appearance" and
                            d.can_start and d.spatial_support and .36 <= d.score < .60 and
                            all(iou(d.box,p.box) < .35 for p in protected)]
                if suspects:
                    from .recording_motion import verified_motion
                    suspect = max(suspects,key=lambda d: d.score)
                    middle = gray_at(anchor)
                    sy,sx = np.divide(middle.shape,image.shape[:2])
                    units = np.array([sx,sy,sx,sy])
                    if verified_motion(middle,gray_at(anchor-2),gray_at(anchor+2),suspect.box*units):
                        found.append(suspect)
                        rejected = [(d,why) for d,why in rejected if d is not suspect]
                        motion_verified.append(anchor)
            # A wide box from one view can drift when the aircraft turns.
            # Check its last nearby footprint before changing the outline.
            visible_aircraft = [d for d in found if d.label == "Drone" and d.can_start]
            remaining = slack-(monotonic()-began)
            if detail_time() and len(visible_aircraft) == 1 and anchor-stride >= start and anchor_lead-(monotonic()-began) >= .78:
                outline = visible_aircraft[0]
                im_h,im_w = image.shape[:2]
                width,height = outline.box[2:]-outline.box[:2]
                if (not outline.spatial_support and .50 <= outline.score < .62 and
                    width >= .065*im_w and height < .11*im_h):
                    from .recording_motion import track_neighbor
                    prior = anchor-stride
                    center = (outline.box[:2]+outline.box[2:])*.5/np.array([im_w,im_h])
                    nearby, _ = self.measure(reader.color(prior),("Drone",),quick=True,focus=center)
                    for observation in nearby:
                        if not observation.can_start or observation.score < .58:
                            continue
                        box = track_neighbor(gray_at,prior,anchor,observation,image.shape)
                        if box is None or iou(box,outline.box) < .24:
                            continue
                        if (box[2:]-box[:2]).prod()*1.60 > width*height:
                            continue
                        conflicts = [d for d in found if d is not outline and (d.can_start or d.label == "Car")]
                        conflicts.extend(d for d,why in rejected if why != "background_appearance")
                        if car_index == anchor:
                            conflicts.extend(cars)
                        if any(iou(box,d.box) >= .35 for d in conflicts):
                            continue
                        found = [replace(d,box=box) if d is outline else d for d in found]
                        outlines_checked.append(anchor)
                        break
            if detail_time() and visible_aircraft and not outlines_checked and anchor+stride < end and remaining >= .55:
                # When a second outline is clearly separate from the
                # accepted object, use a small neighboring view to verify it.
                protected = [d for d in found if d.can_start or d.label == "Car"]
                protected.extend(d for d,why in rejected if why != "background_appearance")
                if car_index == anchor:
                    protected.extend(cars)
                suspects = [d for d,why in rejected if why == "background_appearance" and
                            d.can_start and not d.spatial_support and .40 <= d.score < .54 and
                            all(iou(d.box,p.box) < .10 for p in protected)]
                if suspects:
                    from .recording_motion import track_neighbor
                    next_frame = anchor+stride
                    im_h,im_w = image.shape[:2]
                    suspect = max(suspects,key=lambda d: d.score)
                    center = (suspect.box[:2]+suspect.box[2:])*.5/np.array([im_w,im_h])
                    nearby, _ = self.measure(reader.color(next_frame),("Drone",),quick=True,focus=center)
                    for observation in nearby:
                        if not observation.can_start or observation.score < .60:
                            continue
                        box = track_neighbor(gray_at,next_frame,anchor,observation,image.shape)
                        if box is None or iou(box,suspect.box) < .43 or any(iou(box,p.box) >= .15 for p in protected):
                            continue
                        found.append(replace(observation,box=box))
                        rejected = [(d,why) for d,why in rejected if d is not suspect]
                        motion_verified.append(anchor)
                        break
            samples[anchor] = image,found,rejected
            aircraft_samples.append(anchor)
            index = (end-1)//stride*stride
            strong = bool(motion_verified or any(d.label=="Drone" and d.can_start and d.score>=.52 for d in found))
            # A tentative aircraft rejected as background can be verified on
            # the next available frame, then tracked back over the short gap.
            blocked = not strong and any(why == "background_appearance" and
                                         d.score >= .60 and d.spatial_support for d,why in rejected)
            spent = monotonic()-began
            background = [d for d,why in rejected if why == "background_appearance"]
            recent = state.get("drone_focus")
            nearby = recent is not None and 0 < anchor-recent[0] <= round(fps*2.7) and recent[3] < .11
            center = None
            if nearby:
                center = vicinity[:2] if vicinity is not None else recent[1:3]
            previous = anchor-stride
            image_size = np.array([image.shape[1],image.shape[0]])
            displaced = (strong and center is not None and recent[3] <= .05 and anchor-recent[0] <= 1.4*fps and
                         all(np.linalg.norm(d.box.reshape(2,2).mean(axis=0)/image_size-center) >= .18
                             for d in found if d.label == "Drone" and d.can_start))
            recent_interior = (nearby and anchor-recent[0] <= 1.4*fps and
                               all(.09 < coordinate < .91 for coordinate in recent[1:3]))
            missing = not strong and (recent is None or recent_interior)
            prior_recovered = False
            if detail_time() and previous >= start and not blocked and (missing or displaced) and anchor_lead-spent >= .92:
                # Large camera banks can hide the silhouette at the scheduled
                # sample. Check a neighboring instant before retrying the same pose.
                if abs(estimate_roll(image)) >= (48 if displaced or recent is None else 27):
                    from .recording_motion import verified_projection

                    # In a two-aircraft scene, search near the last confirmed
                    # small target to avoid reprocessing the rest of the sky.
                    view = (*recent[1:3],.44) if displaced else None
                    observations,_ = self.measure(reader.color(previous),("Drone",),quick=True,region_budget=1,
                                                   tile_phase=bool(slot%2),local_view=view)
                    aircraft_samples.append(previous)
                    protected = [d for d in found if d.can_start or d.label == "Car"]
                    protected.extend(d for d,why in rejected if why != "background_appearance")
                    if car_index == anchor:
                        protected.extend(cars)
                    for observation in observations:
                        credible = (observation.score >= .60 if displaced else
                                    observation.spatial_support and observation.score >= .40)
                        if not observation.can_start or not credible:
                            continue
                        projected = verified_projection(gray_at,previous,anchor,observation,image.shape,.76)
                        if projected is None or any(iou(projected,d.box) >= .20 for d in protected):
                            continue
                        w,h = projected[2:]-projected[:2]
                        if (detail_time() and not displaced and observation.score < .56 and w >= 1.55*h and
                                .04 <= w/image.shape[1] <= .085 and anchor_lead-(monotonic()-began) >= .68):
                            # The projected box can carry the previous pose's
                            # height. Accept a tighter outline from this frame.
                            focus = projected.reshape(2,2).mean(axis=0)/image_size
                            details,_ = self.measure(image,("Drone",),quick=True,local_view=(*focus,.18),
                                                     source_views=source_views)
                            for d in details:
                                area = (d.box[2:]-d.box[:2]).prod()
                                if (d.can_start and d.score >= .57 and .52*w*h <= area <= .91*w*h
                                        and iou(d.box,projected) >= .57
                                        and all(iou(d.box,p.box) < .20 for p in protected)):
                                    projected = d.box
                                    break
                        found = found+[replace(observation,box=projected)]
                        rejected = [(d,why) for d,why in rejected if why != "background_appearance"
                                    or iou(d.box,projected) < .35]
                        samples[anchor] = image,found,rejected
                        background = [d for d,why in rejected if why == "background_appearance"]
                        motion_verified.append(anchor)
                        strong = prior_recovered = True
                        break
                    spent = monotonic()-began
            # A paused seek can finish checking its selected picture even
            # when the running playback budget would skip this extra pass.
            if detail_time() and not strong and not prior_recovered and (seek_target or anchor_lead-spent >= 1.05):
                phase = bool(slot%2)
                bank = estimate_roll(image)
                long_prior = anchor-2*stride
                edge_was_visible = (nearby and 0 < anchor-recent[0] <= 1.4*fps and
                                    any(coordinate <= .10 or coordinate >= .90 for coordinate in recent[1:3]))
                bank_candidate = None
                seeded_outline = any(d.label == "Drone" and d.can_start and d.score >= .40 for d in found)
                if abs(bank) >= 68 and edge_was_visible and long_prior >= start:
                    aircraft_samples.append(long_prior)
                    bank_candidate = self.recover_steep_bank(reader,gray_at,image,anchor,long_prior,bank,phase)
                elif (30 <= abs(bank) <= 55 and not nearby and not blocked and
                      (recent is not None or seeded_outline)):
                    bank_candidate = self.refine_banked_outline(image,source_views,phase)
                if bank_candidate is not None:
                    # Replace a weak broad view of this particular aircraft.
                    # Separately verified objects still keep their own boxes.
                    duplicates = {id(d) for d in found if d.label == "Drone" and d.score < .50 and
                                  not d.spatial_support and iou(d.box,bank_candidate.box) >= .50}
                    protected = [d for d in found if (d.can_start or d.label == "Car") and id(d) not in duplicates]
                    protected.extend(d for d,why in rejected if why != "background_appearance")
                    if car_index == anchor:
                        protected.extend(cars)
                    if all(iou(bank_candidate.box,d.box) < .20 for d in protected):
                        found = [d for d in found if id(d) not in duplicates]+[bank_candidate]
                        rejected = [(d,why) for d,why in rejected if why != "background_appearance"
                                    or iou(d.box,bank_candidate.box) < .35]
                        samples[anchor] = image,found,rejected
                        background = [d for d,why in rejected if why == "background_appearance"]
                        motion_verified.append(anchor)
                        strong = prior_recovered = True
                spent = monotonic()-began
            recrop = (not strong and not blocked and not detail and
                      any(d.spatial_support and d.score >= .34 for d in background) and
                      spent < .82 and slack-spent >= .65)
            grain = 0.
            if (not strong and not blocked and
                    (not recrop and slack-spent >= 1.05 or center is not None and anchor_lead-spent >= .65)):
                from .image_quality_methods import grain_level
                grain = grain_level(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
            moderate = any(d.score >= .33 for d in background)
            noisy_region = grain >= 24 and center is not None
            confirm_outline = noisy_region and any(d.score >= .45 for d in background) and anchor+2*stride < end
            if confirm_outline:
                # With a strong but ambiguous outline, a distinct source
                # picture provides better evidence than filtering it again.
                recrop = recover = False
            elif noisy_region:
                recover = spent <= .85 and anchor_lead-spent >= .68
            else:
                recover = (grain >= 24 and spent+.40 < .83 or
                           10 <= grain < 24 and moderate and spent < .58) and slack-spent >= 1.05
            if recover or recrop:
                # Retry the actual measurement before checking a different
                # instant. Keep the unfiltered observations when they agree.
                index = anchor
            elif not strong and anchor+stride < end:
                index = anchor+stride
            retry = recover or recrop
            reserve = (not prior_recovered and
                       (retry or blocked and spent < .90 and slack-spent >= .56 or
                        not blocked and not confirm_outline and spent+.24 < min(.66,slack+.05)))
            if detail_time() and start <= index < end and reserve and (index != anchor or retry):
                spare_image = image if index == anchor else reader.color(index)
                regions = 2 if recover and grain >= 24 and spent+.55 < min(.91,slack) else int(blocked or retry)
                if recover:
                    recovered_frames.append(index)
                local_view = None
                if recover and grain >= 24 and center is not None:
                    local_view = (*center,.44)
                    local_samples.append(index)
                proposals, spare_rejections = self.measure(
                    spare_image,("Drone",),quick=True,region_budget=regions,
                    recover_luminance=recover,tile_phase=bool(slot%2) != recrop,
                    source_views=source_views if index == anchor and recrop else None,
                    local_view=local_view)
                confirmed = [d for d in proposals if d.can_start and
                             (d.score >= .56 or d.score >= .50 and d.spatial_support)]
                if index == anchor:
                    protected = [p for p in found if p.can_start or p.label == "Car"]
                    protected.extend(d for d,why in rejected if why != "background_appearance")
                    if car_index == anchor:
                        protected.extend(cars)
                    if local_view is None:
                        accepted = [d for d in proposals if d.can_start and d.spatial_support and
                                    (d.score >= .50 or any(p.score >= .33 and iou(d.box,p.box) >= .55
                                                          for p in background)) and
                                    all(iou(d.box,p.box) < .35 for p in protected)]
                    else:
                        h,w = image.shape[:2]
                        unit = np.array([w,h])
                        accepted = [d for d in proposals if d.can_start and d.score >= .56 and
                                    np.linalg.norm(d.box.reshape(2,2).mean(axis=0)/unit-center) <= .18 and
                                    all(iou(d.box,p.box) < .35 for p in protected)]
                        if (detail_time() and len(accepted) == 1 and previous >= start and
                            (accepted[0].box[2]-accepted[0].box[0])/w < .68*recent[3] and
                            anchor_lead-(monotonic()-began) >= .46):
                            # A crop may pick up one wing. Check whether a wider
                            # observation from an earlier frame covers that part.
                            from .recording_motion import verified_projection

                            focus = accepted[0].box.reshape(2,2).mean(axis=0)/unit
                            local_samples.append(previous)
                            observations,_ = self.measure(reader.color(previous),("Drone",),quick=True,
                                                          local_view=(*focus,.52))
                            for observation in observations:
                                if not observation.can_start or observation.score < .50:
                                    continue
                                projected = verified_projection(gray_at,previous,anchor,observation,image.shape,.60)
                                if projected is None or iou(projected,accepted[0].box) < .26:
                                    continue
                                growth = (projected[2]-projected[0])/(accepted[0].box[2]-accepted[0].box[0])
                                if 1.16 <= growth <= 2.4 and all(iou(projected,p.box) < .35 for p in protected):
                                    accepted[0] = replace(observation,box=projected)
                                    outlines_checked.append(anchor)
                                    break
                    if accepted:
                        unpaired = [d for d in found if d.can_start or d.label != "Drone" or
                                    all(iou(d.box,p.box) < .35 for p in accepted)]
                        remaining = [(d,why) for d,why in rejected if
                                     all(why != "background_appearance" or iou(d.box,p.box) < .35
                                         for p in accepted)]
                        samples[index] = image, unpaired+accepted, remaining
                else:
                    samples[index] = spare_image, confirmed, spare_rejections
                    aircraft_samples.append(index)
            aircraft_seen = any(d.label == "Drone" and d.can_start and (d.score >= .52 or d.spatial_support)
                                for _,items,_ in samples.values() for d in items)
            remaining = (anchor_lead if noisy_region else slack)-(monotonic()-began)
            if (detail_time() and center is not None and not blocked and not aircraft_seen and remaining >= .94 and
                    2 <= anchor < state["total"]-2 and recent[3] >= .02 and anchor-recent[0] <= 1.4*fps):
                _,current,unverified = samples[anchor]
                protected = [d for d in current if d.can_start or d.label == "Car"]
                protected.extend(d for d,why in unverified if why != "background_appearance")
                if car_index == anchor:
                    protected.extend(cars)
                recovered = self.recover_recent_aircraft(reader,gray_at,image,anchor,start,stride,
                                                         center,recent[3],bool(slot%2),protected)
                if recovered is not None:
                    earlier,proposal = recovered
                    local_samples.append(earlier)
                    if earlier not in aircraft_samples:
                        aircraft_samples.append(earlier)
                    remaining_rejections = [(d,why) for d,why in unverified if
                                            why != "background_appearance" or iou(d.box,proposal.box) < .35]
                    samples[anchor] = image,current+[proposal],remaining_rejections
                    motion_verified.append(anchor)
                    aircraft_seen = True
                remaining = (anchor_lead if noisy_region else slack)-(monotonic()-began)
            deadline = .63 if confirm_outline else .82 if noisy_region else 1.12
            if detail_time() and center is not None and not blocked and not aircraft_seen and remaining >= deadline:
                # Check a different instant from the main measurement before
                # giving up on a recently verified aircraft. The overlay still
                # needs a fresh detector result and a verified track back.
                if not grain:
                    from .image_quality_methods import grain_level
                    grain = grain_level(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
                offset = 2 if grain >= 24 and any(d.score >= .45 for d in background) else 1
                neighbor = anchor+stride*offset
                if neighbor < end:
                    pixels = reader.color(neighbor)
                    local_samples.append(neighbor)
                    h,w = pixels.shape[:2]
                    unit = np.array([w,h])
                    _,old_objects,old_rejections = samples.get(neighbor,(pixels,[],[]))
                    protected = [d for d in old_objects if d.label == "Car"]
                    protected.extend(d for d,why in old_rejections if why != "background_appearance")
                    if car_index == neighbor:
                        protected.extend(cars)
                    views = [(*center,.44 if grain >= 24 else .36)]
                    if confirm_outline:
                        # Anchor the wider crop on the last independent
                        # measurement. A moving track can shift a small
                        # aircraft between model-grid cells on each retry.
                        fixed_center = tuple(round(float(value),3) for value in recent[1:3])
                        views.insert(0,(*fixed_center,.52))
                    chosen = None
                    for view_index,view in enumerate(views):
                        if not detail_time() or view_index and anchor_lead-(monotonic()-began) < .45:
                            break
                        local, _ = self.measure(pixels,("Drone",),quick=True,local_view=view)
                        chosen = next((d for d in local if d.can_start and d.score >= .56 and
                                       np.linalg.norm(d.box.reshape(2,2).mean(axis=0)/unit-center) <= .18 and
                                       all(iou(d.box,p.box) < .35 for p in protected)),None)
                        if chosen is not None:
                            break
                    if chosen is not None:
                        if neighbor not in samples:
                            aircraft_samples.append(neighbor)
                        remaining = [(d,why) for d,why in old_rejections if why != "background_appearance"
                                     or iou(d.box,chosen.box) < .35]
                        samples[neighbor] = pixels,old_objects+[chosen],remaining
                        candidates = [d for d in background if d.can_start and d.score >= .35]
                        verification_slack = (anchor_lead if noisy_region else slack)-(monotonic()-began)
                        if candidates and verification_slack >= (.40 if noisy_region else .64):
                            from .recording_motion import track_neighbor
                            projected = track_neighbor(gray_at,neighbor,anchor,chosen,image.shape)
                            if projected is not None:
                                best = max(candidates,key=lambda d: iou(d.box,projected))
                                old_image,old_found,old_rejected = samples[anchor]
                                conflicts = [d for d in old_found if d.can_start or d.label == "Car"]
                                conflicts.extend(d for d,why in old_rejected if why != "background_appearance")
                                if car_index == anchor:
                                    conflicts.extend(cars)
                                if iou(best.box,projected) >= .43 and all(iou(best.box,d.box) < .35 for d in conflicts):
                                    accepted = replace(chosen,box=best.box)
                                    remaining = [(d,why) for d,why in old_rejected if d is not best]
                                    samples[anchor] = old_image,old_found+[accepted],remaining
                                    outlines_checked.append(anchor)
            if cars:
                image,found,rejected = samples.get(car_index,(car_image,[],[]))
                samples[car_index] = image,found+cars,rejected
            for measured_index,(pixels,objects,_) in sorted(samples.items(),reverse=True):
                aircraft = [d for d in objects if d.label == "Drone" and d.can_start and
                            (d.score >= .53 or d.spatial_support)]
                if not aircraft:
                    continue
                best = max(aircraft,key=lambda d: d.score)
                h,w = pixels.shape[:2]
                u,v = best.box.reshape(2,2).mean(axis=0)/np.array([w,h])
                state["drone_focus"] = (measured_index,u,v,(best.box[2]-best.box[0])/w)
                break

        decisions_done = monotonic()
        if self.prepare_view and reader.colors and end < state["total"] and (start == 0 or slack >= .35):
            # Run the next independent wide view while the current boxes are
            # tracked. Crops, appearance checks and cars still run as usual.
            headroom = slack + (end-start)/fps - (decisions_done-began)
            self.prepare_next_view(state,end,min(end+span,state["total"]),span,stride,headroom)

        def result(rows):
            return dict(start=start,next=end,window=span,rows=rows,fps=fps,total=state["total"],
                        processing_ms=round((monotonic()-began)*1000),luminance_frames=recovered_frames,
                        base_ms=round((base_done-began)*1000),
                        refinement_ms=round((decisions_done-base_done)*1000),
                        aircraft_samples=aircraft_samples,motion_verified=motion_verified,
                        motion_refined=outlines_checked,local_frames=local_samples,
                        flow_recoveries=tracker.recovered-recovered_before)

        if reader.archive and not tracker.tracks and not any(d.can_start for _,ds,_ in samples.values() for d in ds):
            # No measurement can start a track in this window. Keep the last
            # frame for the next shot check and avoid decoding unused pixels.
            tracker.advance(gray_at(end-1),end-1)
            return result([[i in samples,[]] for i in range(start,end)])

        def visible(current, size, index, gray):
            output = []
            for track in current.visible_tracks():
                if (reader.archive and 2 <= index < state["total"]-2 and track.label == "Drone" and
                        not track.from_detector and current.index-track.last_strong >= 8):
                    from .recording_motion import follows_scenery

                    # Reliable local motion on both sides can show that flow
                    # has latched onto the landscape after losing the aircraft.
                    if follows_scenery(gray,gray_at(index-2),gray_at(index+2),track.box):
                        track.visible = False
                        track.flow_lost = max(1,track.flow_lost)
                        continue
                output.append(dict(id=track.id,label=track.label,score=round(track.score,3),
                                   box=(track.box/size).round(6).tolist()))
            return output

        def backward_rows(seed_index, prior, size):
            recovered = []
            for step in range(1,seed_index-start+1):
                slot = seed_index-start-step
                small = gray_at(start+slot) if reader.archive else gray_frames[slot]
                if prior.advance(small,step):
                    break
                candidates = visible(prior,size,start+slot,small)
                if not candidates:
                    break
                recovered.append((slot,candidates))
            return recovered

        if tracking_pixels is not None:
            tracking_pixels.result()
        for index in range(start,end):
            if reader.archive and not tracker.tracks and index not in samples and index+1 < end:
                # Backward tracking reads these pictures only if a later
                # measurement actually starts an overlay over them.
                rows.append([False,[]])
                continue
            measure_from_source = not reader.archive and index == anchor
            small,image = (gray_at(index),None) if reader.archive else reader.frame(index,measure_from_source)
            if measure_from_source:
                found,rejected = self.measure(image,quick=slot%2==0)
                samples[index] = image,found,rejected
                aircraft_samples.append(index)
            measured = index in samples
            if not reader.archive:
                gray_frames.append(small)
            size = np.array([small.shape[1],small.shape[0]]*2)
            tracker.advance(small,index)
            if measured:
                image,found,rejected = samples[index]
                height,width = image.shape[:2]
                scale = size/np.array([width,height]*2)
                tracker.correct([replace(d,box=d.box*scale) for d in found],index,
                                [(replace(d,box=d.box*scale),why) for d,why in rejected])
                aircraft = [d for d in found if d.label == "Drone" and d.can_start and
                            (d.spatial_support or d.score >= .55)]
                # The horizon estimate can drop out when the sky is nearly
                # vertical. A small, measured aircraft at the edge can still
                # be checked in the neighboring pictures.
                near_edge = any(
                    max((d.box[2]-d.box[0])/width,(d.box[3]-d.box[1])/height) <= .09 and
                    min(d.box[0]/width,d.box[1]/height,1-d.box[2]/width,1-d.box[3]/height) < .09
                    for d in aircraft
                )
                during_turn = bool(aircraft) and (near_edge or abs(estimate_roll(image)) >= 30)
                tracker.reference(small,tracker.tracks,index,during_turn)
                seeds = [t for t in tracker.visible_tracks() if t.from_detector]
                seed_ids = {t.id for t in seeds}
                if seeds and any(not seed_ids.issubset(t["id"] for t in earlier[1]) for earlier in rows):
                    from .file_tracker import FileTracker
                    prior=FileTracker(tracker.max_gap)
                    prior.advance(small,0)
                    prior.tracks=deepcopy(seeds)
                    for t in prior.tracks:
                        t.last_detection=t.last_strong=0
                        if t.velocity is not None: t.velocity=-t.velocity
                    prior.reference(small,prior.tracks,0,during_turn)
                    task = self.backfill_worker.submit(backward_rows,index,prior,size)
                    pending_pixels.callback(task.result)
                    backward.append(task)
            rows.append([measured,visible(tracker,size,index,small)])

        # Merge newest seeds first, just as in the serial pass, so overlap
        # rejection remains independent of worker completion order.
        for task in reversed(backward):
            for slot,candidates in task.result():
                seen={t["id"] for t in rows[slot][1]}
                for t in candidates:
                    if t["id"] not in seen and not any(
                            t["label"]==other["label"] and overlap(t["box"],other["box"])>.25 for other in rows[slot][1]):
                        rows[slot][1].append(t)
        return result(rows)
