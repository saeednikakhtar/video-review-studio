"""Recover detail in a noisy, ground-facing region from nearby source pixels."""

import cv2 as cv
import numpy as np


def ground_region(image):
    sample = image[::6,::6]
    b,g,r = cv.split(sample.astype(np.int16))
    sky = (b-r > 12) & (b+g+r > 315)
    if not .12 < sky.mean() < .72:
        return None
    height,width = sky.shape
    h,w = round(height*.62),round(width*.62)
    regions = [(x,y) for y in (0,height-h) for x in (0,width-w)]
    x,y = min(regions,key=lambda xy:sky[xy[1]:xy[1]+h,xy[0]:xy[0]+w].mean())
    if sky[y:y+h,x:x+w].mean() > .13:
        return None
    return x/width,y/height,w/width,h/height


def aligned_luma(reference, neighbors):
    def thumbnail(gray):
        h,w = gray.shape
        return cv.GaussianBlur(cv.resize(gray,(w//2,h//2),interpolation=cv.INTER_AREA),(3,3),.8)

    height,width=reference.shape
    anchor=thumbnail(reference)
    sh,sw=anchor.shape
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    x,y=np.meshgrid(np.arange(width,dtype=np.float32),np.arange(height,dtype=np.float32))
    sx,sy=np.meshgrid(np.arange(sw,dtype=np.float32),np.arange(sh,dtype=np.float32))
    total=reference.astype(np.float32)
    count=np.ones(reference.shape,dtype=np.uint8)
    kept=1
    for i,other in enumerate(neighbors):
        candidate=thumbnail(other)
        forward=flow.calc(anchor,candidate,None)
        backward=flow.calc(candidate,anchor,None)
        reverse=cv.remap(backward,sx+forward[:,:,0],sy+forward[:,:,1],cv.INTER_LINEAR)
        consistent=(np.linalg.norm(forward+reverse,axis=2)<1.2).astype(np.uint8)
        if np.count_nonzero(consistent)<.55*consistent.size:
            if kept+len(neighbors)-i-1 < 5:
                return None
            continue
        motion=cv.resize(forward,(width,height),interpolation=cv.INTER_LINEAR)*2
        xx,yy=x+motion[:,:,0],y+motion[:,:,1]
        mask=cv.resize(consistent,(width,height),interpolation=cv.INTER_NEAREST)
        mask &= ((xx>=0)&(xx<width-1)&(yy>=0)&(yy<height-1)).astype(np.uint8)
        total+=cv.remap(other,xx,yy,cv.INTER_LINEAR)*mask
        count+=mask
        kept+=1
    return np.rint(total/count).astype(np.uint8) if kept>=5 else None


def restored_ground(image, read_gray, index, frame_count):
    raw = cv.cvtColor(image[::2,::2].copy(),cv.COLOR_BGR2GRAY)
    if np.median(cv.absdiff(raw,cv.medianBlur(raw,3))) < 22:
        return None
    region = ground_region(image)
    if region is None:
        return None
    center=read_gray(index)
    height,width=center.shape
    u,v,w,h=region
    x,y=round(u*width),round(v*height)
    right,bottom=min(width,x+round(w*width)),min(height,y+round(h*height))
    # Only this ground crop reaches the vehicle model. Keep surrounding pixels
    # for the flow search without restoring the sky and opposite side as well.
    context=40
    l,t=max(0,x-context),max(0,y-context)
    r,b=min(width,right+context),min(height,bottom+context)
    neighbors=[read_gray(i)[t:b,l:r] for i in range(max(0,index-4),min(frame_count,index+5)) if i!=index]
    luma=aligned_luma(center[t:b,l:r],neighbors)
    if luma is None:
        return None
    yuv=cv.cvtColor(cv.resize(image,(width,height),interpolation=cv.INTER_AREA),cv.COLOR_BGR2YCrCb)
    contrast=cv.createCLAHE(clipLimit=1.6,tileGridSize=(8,5)).apply(luma)
    yuv[y:bottom,x:right,0]=contrast[y-t:bottom-t,x-l:right-l]
    yuv[:,:,1:]=cv.GaussianBlur(yuv[:,:,1:],(5,5),1.2)
    restored=cv.cvtColor(yuv,cv.COLOR_YCrCb2BGR)
    scale=np.array([image.shape[1]/width,image.shape[0]/height]*2)
    return restored,(x,y,right-x,bottom-y),scale
