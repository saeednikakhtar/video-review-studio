"""Verify that a small proposed object moves separately from the scenery."""

import cv2 as cv
import numpy as np


def independent_displacements(center, neighbors, box):
    """Return foreground motion relative to a local camera transform in each neighbor."""
    h, w = center.shape
    x1, y1, x2, y2 = np.rint(box).astype(int)
    span = max(x2-x1, y2-y1)
    if not 12 <= span <= .12*w or min(x2-x1, y2-y1) < 8:
        return []
    margin = max(34, 2*span)
    l, t, r, b = max(0,x1-margin), max(0,y1-margin), min(w,x2+margin), min(h,y2+margin)
    patch = center[t:b,l:r]
    x1, y1, x2, y2 = x1-l, y1-t, x2-l, y2-t
    if min(x1,y1,r-l-x2,b-t-y2) < 4:
        return []
    near = np.zeros_like(patch)
    near[y1:y2,x1:x2] = 255
    far = np.full_like(patch,255)
    pad = max(5,span//4)
    far[max(0,y1-pad):y2+pad,max(0,x1-pad):x2+pad] = 0
    object_points = cv.goodFeaturesToTrack(patch,12,.025,3,mask=near)
    ground_points = cv.goodFeaturesToTrack(patch,36,.025,7,mask=far)
    if object_points is None or ground_points is None or len(object_points) < 5 or len(ground_points) < 10:
        return []
    n = len(object_points)
    points = np.concatenate((object_points,ground_points))
    signatures = []
    for nearby in neighbors:
        other = nearby[t:b,l:r]
        moved, ok, _ = cv.calcOpticalFlowPyrLK(patch,other,points,None,winSize=(19,19),maxLevel=2)
        if moved is None:
            return []
        back, reverse, _ = cv.calcOpticalFlowPyrLK(other,patch,moved,None,winSize=(19,19),maxLevel=2)
        if back is None:
            return []
        xy, dst = points[:,0], moved[:,0]
        valid = (ok[:,0] > 0) & (reverse[:,0] > 0) & (np.linalg.norm(back[:,0]-xy,axis=1) < 1.35)
        inside, outside = valid[:n], valid[n:]
        if inside.sum() < 5 or outside.sum() < 10:
            return []
        matrix, votes = cv.estimateAffinePartial2D(xy[n:][outside],dst[n:][outside],
                                                    ransacReprojThreshold=1.6,maxIters=100)
        if matrix is None or votes.mean() < .72:
            return []
        heading = matrix[:,:2]
        if not .90 < np.linalg.det(heading) < 1.10:
            return []
        predicted = xy[:n][inside] @ heading.T + matrix[:,2]
        residual = dst[:n][inside]-predicted
        typical = np.median(residual,axis=0)
        spread = np.median(np.linalg.norm(residual-typical,axis=1))
        fastest = np.linalg.norm(residual,axis=1).max()
        signatures.append((typical,spread,fastest))
    return signatures


def verified_motion(center, before, after, box):
    signatures = independent_displacements(center,(before,after),box)
    if len(signatures) != 2:
        return False
    (back,uncertainty_before,_),(forward,uncertainty_after,_) = signatures
    speeds = np.linalg.norm([back,forward],axis=1)
    # Two opposed observations are much harder for repeating texture to fake.
    return bool(speeds.min() >= 3 and speeds.max() <= 2.8*speeds.min() and
                max(uncertainty_before,uncertainty_after) < .42*speeds.min() and
                np.dot(back,forward) <= -.68*speeds.prod())


def follows_scenery(center, before, after, box):
    signatures = independent_displacements(center,(before,after),box)
    if len(signatures) != 2:
        return False
    # A small aircraft can occupy only a corner of the box. A median that
    # follows the landscape cannot rule out faster features in that corner.
    return all(np.linalg.norm(offset) <= 1.0 and spread <= .8 and fastest <= 2.4
               for offset,spread,fastest in signatures)


def track_neighbor(gray_at, begin, end, observation, color_shape):
    """Track a verified neighboring detection onto the current source picture."""
    from dataclasses import replace
    from .file_tracker import FileTracker

    gray = gray_at(begin)
    sy,sx = np.divide(gray.shape,color_shape[:2])
    scale = np.array([sx,sy,sx,sy])
    span = abs(end-begin)
    direction = 1 if end >= begin else -1
    tracker = FileTracker(span+1)
    tracker.advance(gray,0)
    tracker.correct([replace(observation,box=observation.box*scale)],0)
    tracker.reference(gray,tracker.tracks,0)
    for step in range(1,span+1):
        if tracker.advance(gray_at(begin+direction*step),step) or not tracker.visible_tracks():
            return None
    return tracker.visible_tracks()[0].box/scale


def verified_projection(gray_at, begin, end, observation, color_shape, minimum_agreement):
    """Keep a transferred box only when tracking returns it to its original position."""
    from dataclasses import replace
    from .detectors import iou

    projected = track_neighbor(gray_at,begin,end,observation,color_shape)
    if projected is None:
        return None
    returned = track_neighbor(gray_at,end,begin,replace(observation,box=projected),color_shape)
    if returned is None or iou(returned,observation.box) < minimum_agreement:
        return None
    return projected
