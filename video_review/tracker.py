"""Class-aware association and short-range optical flow between detections."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detectors import iou, same_object


@dataclass
class Track:
    id: int
    label: str
    box: np.ndarray
    score: float
    model: str
    last_detection: int
    last_strong: int
    hits: int = 1
    visible: bool = True
    from_detector: bool = True
    flow_lost: int = 0
    velocity: np.ndarray | None = None
    spatial_support: bool = False


class Tracker:
    def __init__(self, max_gap):
        self.max_gap = max_gap
        self.next_id = 1
        self.tracks = []
        self.previous = None
        self.thumbnail = None
        self.cuts = 0

    def new_scene(self, gray):
        thumb = cv.resize(gray, (80, 48), interpolation=cv.INTER_AREA)
        old = self.thumbnail
        self.thumbnail = thumb
        if old is None:
            return False
        difference = cv.absdiff(thumb, old)
        return np.mean(difference) > 31 and np.mean(difference > 30) > .55

    def follow(self, gray, track):
        height, width = gray.shape
        x1, y1, x2, y2 = np.round(track.box).astype(int)
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return False
        patch = self.previous[y1:y2, x1:x2]
        points = cv.goodFeaturesToTrack(patch, maxCorners=18, qualityLevel=.055, minDistance=3, blockSize=3)
        if points is None or len(points) < 3:
            return False
        size = min(x2 - x1, y2 - y1)
        win = 15 if size < 45 else 23
        # LK only needs the track neighborhood. Leave room for the original
        # motion bound and the largest window in the image pyramid.
        motion_limit = max(90, size * 1.2)
        margin = int(np.ceil(motion_limit)) + win * 2
        left, top = max(0, x1 - margin) // 4 * 4, max(0, y1 - margin) // 4 * 4
        right, bottom = min(width, x2 + margin), min(height, y2 + margin)
        previous = self.previous[top:bottom, left:right]
        current = gray[top:bottom, left:right]
        points += np.float32([x1 - left, y1 - top])
        predicted = np.ascontiguousarray(points + track.velocity) if track.velocity is not None else None
        flags = cv.OPTFLOW_USE_INITIAL_FLOW if predicted is not None else 0
        moved, ok, errors = cv.calcOpticalFlowPyrLK(previous, current, points, predicted,
                                                   winSize=(win, win), maxLevel=2, flags=flags)
        if moved is None:
            return False
        back, back_ok, _ = cv.calcOpticalFlowPyrLK(current, previous, moved, None, winSize=(win, win), maxLevel=2)
        if back is None:
            return False
        round_trip = np.linalg.norm((back - points)[:, 0], axis=1)
        valid = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (round_trip < 1.8) & (errors[:, 0] < 29)
        if valid.sum() < max(3, (len(points) + 2) // 3):
            return False
        displacement = (moved - points)[valid, 0]
        velocity = np.median(displacement, axis=0)
        spread = np.median(np.linalg.norm(displacement - velocity, axis=1))
        if spread > max(3, size * .18) or np.linalg.norm(velocity) > motion_limit:
            return False
        # A robust scale update keeps the box useful as an object approaches.
        a = points[valid, 0]
        b = moved[valid, 0]
        radius_a = np.linalg.norm(a - np.median(a, axis=0), axis=1)
        radius_b = np.linalg.norm(b - np.median(b, axis=0), axis=1)
        usable = radius_a >= 4
        scale = float(np.clip(np.median(radius_b[usable] / radius_a[usable]), .92, 1.09)) if usable.sum() >= 4 else 1.
        center = (track.box[:2] + track.box[2:]) / 2 + velocity
        half = (track.box[2:] - track.box[:2]) / 2 * scale
        track.box = np.clip(np.r_[center - half, center + half], 0, [width - 1, height - 1] * 2)
        track.velocity = velocity.astype(np.float32)
        return bool((track.box[2:] - track.box[:2]).min() >= 5)

    def advance(self, gray, index):
        cut = self.new_scene(gray)
        if cut:
            self.tracks.clear()
            self.cuts += 1
        if self.previous is not None and not cut:
            for track in self.tracks:
                track.from_detector = False
                track.visible = track.flow_lost == 0 and self.follow(gray, track)
                if not track.visible:
                    track.flow_lost += 1
        self.previous = gray
        self.tracks = [t for t in self.tracks if self.keep(t,index)]
        return cut

    def keep(self, track, index):
        return index-track.last_detection <= self.max_gap

    @staticmethod
    def cost(track, detection, age):
        if track.label != detection.label:
            return 10.
        a, b = track.box, detection.box
        size_a, size_b = a[2:] - a[:2], b[2:] - b[:2]
        area_ratio = size_a.prod() / max(1, size_b.prod())
        if area_ratio < .19 or area_ratio > 5.2:
            return 10.
        distance = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2)
        # A lost feature set gets a small search window for reacquisition.
        allowance = max(12., (np.linalg.norm(size_a) + np.linalg.norm(size_b)) * .34)
        allowance += min(70, 5 * age) if track.flow_lost else 0
        overlap = iou(a, b)
        if overlap < .06 and distance > allowance:
            return 10.
        return .62 * (1 - overlap) + .32 * min(2, distance / allowance) + .06 * min(2, abs(np.log(area_ratio)))

    def correct(self, detections, index, rejected=()):
        rejected_boxes = [d.box for d, _ in rejected]
        # Flow only follows texture. Drop its box when a new detector pass
        # gives stronger evidence about the object occupying that location.
        self.tracks = [t for t in self.tracks if t.label != "Drone" or
                       not any(iou(t.box, box) >= .35 for box in rejected_boxes)]
        matched_tracks = set()
        unused = list(range(len(detections)))
        # Use strong detections first. Weak detections can only continue an existing ID.
        for strong in (True, False):
            tracks = [t for t in self.tracks if t.id not in matched_tracks]
            candidates = [i for i in unused if detections[i].can_start == strong]
            if not tracks or not candidates:
                continue
            costs = np.array([[self.cost(t, detections[i], index - t.last_detection) for i in candidates] for t in tracks])
            rows, cols = linear_sum_assignment(costs)
            for row, col in zip(rows, cols):
                if costs[row, col] > (.99 if strong else .74):
                    continue
                track, idx = tracks[row], candidates[col]
                d = detections[idx]
                if not strong and index - track.last_strong > self.max_gap:
                    continue
                unused.remove(idx)
                matched_tracks.add(track.id)
                track.box, track.score, track.model = d.box.copy(), d.score, d.source
                track.hits += 1
                track.last_detection = index
                if strong:
                    track.last_strong = index
                    track.spatial_support = d.spatial_support
                if track.flow_lost:
                    track.velocity = None
                track.visible, track.from_detector, track.flow_lost = True, True, 0
        for idx in unused:
            d = detections[idx]
            if not d.can_start:
                continue
            if any(t.label == d.label and t.visible and same_object(t.box, d.box) for t in self.tracks):
                continue
            self.tracks.append(Track(self.next_id, d.label, d.box.copy(), d.score, d.source, index, index,
                                     spatial_support=d.spatial_support))
            self.next_id += 1

    def visible_tracks(self):
        eligible = []
        for track in sorted(self.tracks, key=lambda t: (t.from_detector, t.score, t.hits), reverse=True):
            if not track.visible or (track.hits < 2 and track.score < .50 and not track.spatial_support):
                continue
            if any(other.label == track.label and same_object(other.box, track.box) for other in eligible):
                continue
            eligible.append(track)
        # A running car track can disambiguate a drone prediction on the same
        # pixels. The two models' confidence scales are not directly comparable.
        cars = [t for t in eligible if t.label == "Car" and t.score >= .24]
        return [t for t in eligible if t.label != "Drone" or
                not any(iou(t.box, car.box) >= .55 for car in cars)]
