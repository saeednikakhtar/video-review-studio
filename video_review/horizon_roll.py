"""Use a sky–ground boundary as a conservative camera-bank estimate."""

import cv2 as cv
import numpy as np


def estimate_roll(frame):
    preview = cv.resize(frame,(320,180),interpolation=cv.INTER_AREA).astype(np.int16)
    blue,green,red = cv.split(preview)
    sky = np.uint8((blue-red >= 18) & (blue-green >= 4) & (blue+green+red >= 300))
    if not .12 <= sky.mean() <= .88:
        return 0.
    sky = cv.morphologyEx(sky,cv.MORPH_CLOSE,np.ones((9,9),np.uint8))
    sky = cv.morphologyEx(sky,cv.MORPH_OPEN,np.ones((5,5),np.uint8))
    edges = cv.Canny(sky*255,40,120)
    lines = cv.HoughLinesP(edges,1,np.pi/180,30,minLineLength=78,maxLineGap=25)
    if lines is None:
        return 0.
    best = (0.,0.)
    for x1,y1,x2,y2 in lines[:,0]:
        p,q = np.float32((x1,y1)),np.float32((x2,y2))
        delta = q-p
        length = np.linalg.norm(delta)
        normal = np.float32((-delta[1],delta[0]))/length
        middle = p+np.linspace(.1,.9,18)[:,None]*delta
        spread = []
        for offset in (-13,13):
            xs,ys = np.rint(middle+offset*normal).astype(int).T
            valid = (xs>=0)&(xs<320)&(ys>=0)&(ys<180)
            spread.append(float(sky[ys[valid],xs[valid]].mean()) if valid.sum()>=10 else .5)
        contrast = abs(spread[0]-spread[1])
        angle = (np.degrees(np.arctan2(delta[1],delta[0]))+90)%180-90
        if contrast>=.45 and length*contrast>best[0]:
            best = (length*contrast,float(angle))
    return best[1] if abs(best[1])>=12 else 0.
