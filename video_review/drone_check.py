"""Verify drone proposals against alternative explanations for the same pixels."""

from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort


MODEL_FILE = "clip-b32-vision-q8.onnx"
PROMPT_FILE = "clip-b32-prompts.npy"
PART_PROMPT_FILE = "clip-b32-drone-parts.npy"
NAME = "CLIP ViT-B/32 drone verification"
MEAN = np.float32([.48145466, .4578275, .40821073])
STD = np.float32([.26862954, .26130258, .27577711])


class DroneCheck:
    def __init__(self, model_dir, threads, allow_spinning=True):
        model_dir = Path(model_dir)
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        if not allow_spinning:
            settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.encoder = ort.InferenceSession((model_dir / MODEL_FILE).read_bytes(), settings,
                                            providers=["CPUExecutionProvider"])
        self.live = False
        self.prompts = np.load(model_dir / PROMPT_FILE, allow_pickle=False)
        if self.prompts.shape != (14, 512):
            raise ValueError(f"Unexpected prompt embedding shape in {PROMPT_FILE}.")
        self.part_prompts = np.load(model_dir / PART_PROMPT_FILE, allow_pickle=False)
        if self.part_prompts.shape != (7, 512):
            raise ValueError(f"Unexpected prompt embedding shape in {PART_PROMPT_FILE}.")
        lamps = model_dir / "clip-b32-street-lights.npy"
        self.street_lights = np.load(lamps,allow_pickle=False) if lamps.is_file() else None
        hardware = model_dir / "clip-b32-hardware.npy"
        self.hardware = np.load(hardware,allow_pickle=False) if hardware.is_file() else None

    @staticmethod
    def crop_geometry(box, zoom):
        side = max(1, round(float((box[2:] - box[:2]).max()) * zoom))
        center = tuple(float(v) for v in (box[:2] + box[2:]) / 2)
        return side, center

    @staticmethod
    def crop_pixels(frame, side, center):
        patch = cv.getRectSubPix(frame, (side, side), center)
        rgb = cv.resize(patch, (224, 224), interpolation=cv.INTER_CUBIC)[:, :, ::-1] / np.float32(255)
        return ((rgb - MEAN) / STD).transpose(2, 0, 1)

    @classmethod
    def crop(cls, frame, box, zoom):
        return cls.crop_pixels(frame, *cls.crop_geometry(box, zoom))

    def embedding(self, crop):
        # Dynamic quantization can share activation scales across a batch.
        batch = np.ascontiguousarray(crop[None], dtype=np.float32)
        (embedding,) = self.encoder.run(["image_embeds"], {"pixel_values": batch})
        return embedding[0] / max(np.linalg.norm(embedding), 1e-8)

    def box_embedding(self, frame, box, zoom, embeddings):
        # A caller's cache belongs to one source view and one analysis window.
        # The key is the actual crop geometry, including the subpixel center.
        region = self.crop_geometry(box, zoom)
        if embeddings is not None and region in embeddings:
            return embeddings[region]
        value = self.embedding(self.crop_pixels(frame, *region))
        if embeddings is not None and len(embeddings) < 160:
            embeddings[region] = value
        return value

    def looks_like_drone_part(self, frame, box, *, embeddings=None):
        scores = self.box_embedding(frame, box, 1.65, embeddings) @ self.part_prompts.T
        return scores[:4].max() - scores[4:].max() >= .007

    def similarities(self, embeddings, include_controller=False):
        embeddings = np.asarray(embeddings)
        scores = embeddings @ self.prompts.T
        groups = [scores[:, :3].max(axis=1), scores[:, 3:7].max(axis=1), scores[:, 7:].max(axis=1)]
        if include_controller:
            controllers = ((embeddings @ self.hardware[:3].T).max(axis=1)
                           if self.live and self.hardware is not None else np.full(len(embeddings),-1.))
            groups.append(controllers)
        return np.column_stack(groups)

    def edge_car_is_hardware(self, frame, detection, *, embeddings=None):
        if self.hardware is None or detection.source != "YOLO11s VisDrone" or not detection.can_start:
            return False
        h,w = frame.shape[:2]
        x1,y1,x2,y2 = detection.box
        if detection.score >= .80 or (x2-x1)*(y2-y1) > .025*w*h or min(x1/w,y1/h,1-x2/w,1-y2/h) > .08:
            return False
        context = self.box_embedding(frame,detection.box,1.65,embeddings)
        cars = max((context@self.prompts[3:7].T).max(), (context@self.part_prompts[4:].T).max())
        parts = max((context@self.hardware[3:].T).max(), (context@self.part_prompts[:4].T).max())
        return parts-cars > .016

    @staticmethod
    def has_navigation_light(frame, box):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        patch = frame[max(0,y1):y2+1,max(0,x1):x2+1]
        if not patch.size:
            return False
        hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
        hue, saturation, value = cv.split(hsv)
        green = (hue >= 40) & (hue <= 95) & (saturation >= 110) & (value >= 150)
        return bool(np.count_nonzero(green) >= max(5, round(green.size*.002)))

    def reject(self, frame, proposals, *, embeddings=None):
        if not proposals:
            return {}
        if self.live and self.street_lights is not None:
            gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            rejected = {}
            for i, proposal in enumerate(proposals):
                if self.has_light_pole(gray,proposal.box):
                    context = self.box_embedding(frame,proposal.box,3.3,embeddings)
                    # The supporting mast is independent geometric evidence.
                    # JPEG noise can move a nearly tied caption score across zero.
                    if (context @ self.street_lights.T).max()+.016 >= (context @ self.prompts[:3].T).max():
                        rejected[i] = "street_light"
            if rejected:
                indices = [i for i in range(len(proposals)) if i not in rejected]
                other = self.reject_appearance(frame,[proposals[i] for i in indices],embeddings) if indices else {}
                rejected.update({indices[i]:reason for i,reason in other.items()})
                return rejected
        return self.reject_appearance(frame,proposals,embeddings)

    @staticmethod
    def has_light_pole(gray,box):
        x1, _, x2, y2 = box
        width = x2-x1
        if not 8 <= width <= .17*gray.shape[1]:
            return False
        center = (x1+x2)*.5
        rows = np.rint(np.linspace(y2+2,y2+width*1.38,15)).astype(int)
        if rows[-1] >= gray.shape[0] or center-width*.55 < 0 or center+width*.55 >= gray.shape[1]:
            return False
        radius = max(4,round(width*.15))
        offsets = np.arange(-round(width*.15),round(width*.15)+1)
        for slope in (-.12,-.06,0,.06,.12):
            cols = np.rint(center+(rows-rows[0])*slope).astype(int)[:,None]+offsets
            if cols.min()-radius < 0 or cols.max()+radius >= gray.shape[1]:
                continue
            line = gray[rows[:,None],cols].astype(np.int16)
            sides = np.minimum(gray[rows[:,None],cols-radius],gray[rows[:,None],cols+radius])
            if np.any(np.sum((sides>140) & (sides-line>5),axis=0)>=13):
                return True
        return False

    def reject_appearance(self, frame, proposals, embeddings=None):
        tight = self.similarities([self.box_embedding(frame,d.box,1.14,embeddings) for d in proposals],
                                  include_controller=True)
        tight_margin = tight[:, 1:].max(axis=1) - tight[:, 0]
        ambiguous = np.flatnonzero(tight_margin >= .004)
        if not len(ambiguous):
            return {}
        context = self.similarities([self.box_embedding(frame,proposals[i].box,1.65,embeddings) for i in ambiguous],
                                    include_controller=True)
        context_margin = context[:, 1:].max(axis=1) - context[:, 0]
        rejected = {}
        for index, context_scores, margin in zip(ambiguous, context, context_margin):
            a, b = sorted((tight_margin[index], margin))
            close_car = tight[index, 1] - tight[index, 0]
            context_car = context_scores[1] - context_scores[0]
            # A distant aircraft can look like background in the wider crop.
            # Require both views to favor an alternative before discarding it.
            vehicle_match = a >= .004 and close_car >= .001 and context_car >= .015
            background_match = (a >= .018 and b >= .034) or (a >= .009 and b >= .037)
            weak_background = proposals[index].score < .50 and a >= .010 and b >= .022
            # A modest live proposal needs a clean appearance in at least one
            # crop before it can create a track over lights or nearby objects.
            live_uncertain = self.live and proposals[index].can_start and proposals[index].score < .54 and a >= .014
            # The generic appearance encoder can call navigation lights
            # headlights. Geometry and an actual green light must both agree
            # before overriding that appearance-only vote.
            proposal = proposals[index]
            controller = min(tight[index,3]-tight[index,0],context_scores[3]-context_scores[0])
            if controller >= .010:
                rejected[int(index)] = "remote_controller"
                continue
            if self.live and vehicle_match and not background_match and proposal.score >= .63 and np.median(frame[::8,::8]) < 45:
                # With no vehicle detector reporting a matching footprint,
                # a high score plus a partly ambiguous crop is valid evidence.
                if self.has_navigation_light(frame, proposal.box) or (proposal.score >= .70 and a <= .036):
                    continue
            if vehicle_match or background_match or weak_background or live_uncertain:
                vehicle = max(tight[index, 1], context_scores[1])
                background = max(tight[index, 2], context_scores[2])
                rejected[int(index)] = "vehicle_appearance" if vehicle >= background else "background_appearance"
        return rejected
