"""Verify short gaps between measurements against the indexed video pixels."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .tracker import Tracker


@dataclass
class Appearance:
    pixels: np.ndarray
    index: int


class FileTracker(Tracker):
    def __init__(self, max_gap):
        super().__init__(max_gap)
        self.anchors = {}
        self.recent_appearance = {}
        self.turn_seeds = set()
        self.recovered = 0
        self.index = 0

    @staticmethod
    def appearance(gray, track, index):
        height,width = gray.shape
        left,top,right,bottom = np.clip(np.rint(track.box).astype(int),0,(width,height,width,height))
        if min(right-left,bottom-top) < 7 or max(right-left,bottom-top) > 160:
            return None
        patch = gray[top:bottom,left:right]
        if patch.std() < 9:
            return None
        return Appearance(patch.copy(),index)

    def reference(self, gray, tracks, index, during_turn=False):
        for track in tracks:
            if track.label != "Drone" or not track.from_detector or track.last_strong != index:
                continue
            if during_turn:
                self.turn_seeds.add(track.id)
            else:
                self.turn_seeds.discard(track.id)
            self.recent_appearance.pop(track.id,None)
            measured = self.appearance(gray,track,index)
            if measured is not None:
                self.anchors[track.id] = measured
            else:
                self.anchors.pop(track.id,None)

    def advance(self, gray, index):
        self.index = index
        cut = super().advance(gray,index)
        self.anchors = {t.id:self.anchors[t.id] for t in self.tracks if t.id in self.anchors}
        self.recent_appearance = {t.id:self.recent_appearance[t.id] for t in self.tracks
                                  if t.id in self.recent_appearance}
        self.turn_seeds.intersection_update(t.id for t in self.tracks)
        return cut

    def follow_turn(self, gray, track):
        x,y,r,b = np.rint(track.box).astype(int)
        h,w = b-y,r-x
        if not (9 <= min(h,w) and max(h,w) <= 68):
            return False
        speed = track.velocity
        dx,dy = (0,0) if speed is None else np.rint(speed).astype(int)
        radius = 76 if speed is None else max(24,min(48,max(abs(dx),abs(dy))))
        height,width = gray.shape
        # Stop at an exit, even if a similar patch is still inside the image.
        if x+dx < 2 or y+dy < 2 or r+dx > width-2 or b+dy > height-2:
            return False

        def locate(image, patch, px, py, radius, kernel, sigma):
            left,top = max(0,px-radius),max(0,py-radius)
            right,bottom = min(width,px+w+radius),min(height,py+h+radius)
            search = cv.GaussianBlur(image[top:bottom,left:right],kernel,sigma)
            if search.shape[0] <= h or search.shape[1] <= w:
                return None
            scores = cv.matchTemplate(search,patch,cv.TM_CCOEFF_NORMED)
            _,best,_,(u,v) = cv.minMaxLoc(scores)
            scores[max(0,v-4):v+5,max(0,u-4):u+5] = -1
            if best < .77 or best-scores.max() < .08:
                return None
            return left+u,top+v

        # Match the outline after suppressing grain, and require the current
        # pixels to match the previous position in the reverse direction.
        for kernel,sigma in (((5,5),1.1),((9,9),2.1)):
            patch = cv.GaussianBlur(self.previous[y:b,x:r],kernel,sigma)
            if patch.std() < 5:
                break
            position = locate(gray,patch,x+dx,y+dy,radius,kernel,sigma)
            if position is None:
                continue
            u,v = position
            if not (2 <= u and u+w <= width-2 and 2 <= v and v+h <= height-2):
                continue
            current = cv.GaussianBlur(gray[v:v+h,u:u+w],kernel,sigma)
            reverse = locate(self.previous,current,x,y,15,kernel,sigma)
            if reverse is not None and max(abs(reverse[0]-x),abs(reverse[1]-y)) <= 3:
                track.velocity = np.float32((u-x,v-y))
                track.box = np.float32((u,v,u+w,v+h))
                self.recovered += 1
                return True
        return False

    def restore(self, gray, track, anchor, age_limit=13):
        age = self.index-anchor.index
        if not 0 < age <= age_limit:
            return False
        height,width = gray.shape
        center = (track.box[:2]+track.box[2:])*.5
        if track.velocity is not None:
            center += track.velocity
        patch = anchor.pixels
        h,w = patch.shape
        # A fresh seed can cross more than its own width in a single frame.
        radius = min(60,max(22,round(max(w,h)*1.5))) if age <= 3 else min(34,max(10,round(max(w,h)*.52)))
        # A partial box at the edge cannot be recovered from a full template.
        left,top = max(0,round(center[0]-w/2)-radius),max(0,round(center[1]-h/2)-radius)
        right,bottom = min(width,round(center[0]+w/2)+radius),min(height,round(center[1]+h/2)+radius)
        other = gray[top:bottom,left:right]
        if other.shape[0]<=h or other.shape[1]<=w:
            return False
        response = cv.matchTemplate(other,patch,cv.TM_CCOEFF_NORMED)
        _,value,_,(x,y) = cv.minMaxLoc(response)
        if value < (.78 if age > self.max_gap else .73):
            return False
        # Repeated textures can match several positions. Only keep a distinct peak.
        separator = max(3,min(w,h)//3)
        response[max(0,y-separator):y+separator+1,max(0,x-separator):x+separator+1] = -1
        if value-float(response.max()) < .08:
            return False
        box = np.array([left+x,top+y,left+x+w,top+y+h],dtype=np.float32)
        if box[0]<2 or box[1]<2 or box[2]>width-2 or box[3]>height-2:
            return False
        motion = (box[:2]+box[2:]-track.box[:2]-track.box[2:])*.5
        if np.linalg.norm(motion) > (radius if age <= 3 else max(12,max(w,h)*.45)):
            return False
        x1,y1,x2,y2 = box.astype(int)
        candidate = gray[y1:y2,x1:x2]
        # Check edge agreement as well as luminance, then verify the motion in
        # reverse against the last displayed position. Smooth background alone
        # is insufficient for keeping a box when the object leaves the image.
        edges = cv.Laplacian(patch,cv.CV_32F,ksize=3)
        candidate_edges = cv.Laplacian(candidate,cv.CV_32F,ksize=3)
        if cv.matchTemplate(candidate_edges,edges,cv.TM_CCOEFF_NORMED)[0,0] < .24:
            return False
        px,py = np.rint(track.box[:2]).astype(int)
        u,v = max(0,px-9),max(0,py-9)
        region = self.previous[v:min(height,py+h+9),u:min(width,px+w+9)]
        if region.shape[0]<=h or region.shape[1]<=w:
            return False
        _,reverse,_,(rx,ry) = cv.minMaxLoc(cv.matchTemplate(region,candidate,cv.TM_CCOEFF_NORMED))
        if reverse < .70 or abs(u+rx-px)>4 or abs(v+ry-py)>4:
            return False
        track.box = box
        track.velocity = motion.astype(np.float32)
        return True

    def follow(self, gray, track):
        anchor = self.anchors.get(track.id)
        if self.index-track.last_detection > self.max_gap:
            return self.trusted(track,anchor) and self.restore(gray,track,anchor,self.max_gap*2)
        recent = self.recent_appearance.get(track.id)
        if super().follow(gray,track):
            # Refresh the short-term appearance only after forward/backward
            # feature flow succeeded. Keep the detector template separately.
            if (anchor is not None and (track.spatial_support or track.score >= .60) and
                    self.index-(recent or anchor).index >= 3):
                measured = self.appearance(gray,track,self.index)
                if measured is not None:
                    self.recent_appearance[track.id] = measured
            return True
        if anchor is not None and self.restore(gray,track,anchor):
            return True
        if recent is not None and self.restore(gray,track,recent,age_limit=5):
            self.recovered += 1
            return True
        if track.id in self.turn_seeds and self.index-track.last_strong <= 12:
            return self.follow_turn(gray,track)
        return False

    @staticmethod
    def trusted(track, anchor):
        return anchor is not None and (track.spatial_support or track.score >= .65 or track.hits >= 2)

    def keep(self, track, index):
        if super().keep(track,index):
            return True
        anchor = self.anchors.get(track.id)
        # Beyond the normal interval, keep the overlay only while the
        # original aircraft pixels still match the current picture.
        return track.visible and self.trusted(track,anchor) and index-anchor.index <= self.max_gap*2
