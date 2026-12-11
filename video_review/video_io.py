"""Open a recording with the same decoder settings used by the index tools."""

import cv2 as cv


def open_video(path):
    capture = cv.VideoCapture()
    if not capture.open(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2]):
        capture.release()
        raise ValueError("The video could not be decoded. Choose a readable MP4, MOV, MKV, AVI or WebM file.")
    return capture
