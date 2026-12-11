"""Index unannotated source pixels for inexpensive seeking during file playback."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_STORED

import cv2 as cv
import numpy as np

from video_review import SAMPLES_DIR

INTERVAL = 13

def build(source, destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    capture = cv.VideoCapture(str(source),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,3])
    total = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or total <= 0:
        raise ValueError(f"Unable to decode {source}")
    tmp = NamedTemporaryFile(dir=destination.parent,suffix=".tmp",delete=False)
    tmp.close()
    try:
        with ZipFile(tmp.name,"w",compression=ZIP_STORED) as out:
            stat = source.stat()
            meta = {"frames":total,"fps":capture.get(cv.CAP_PROP_FPS),"interval":INTERVAL,
                    "source_bytes":stat.st_size,"source_mtime_ns":stat.st_mtime_ns,
                    "gray_filter":"spatial Gaussian scaled by median residual",
                    "width":int(capture.get(cv.CAP_PROP_FRAME_WIDTH)),"height":int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))}
            out.writestr("source.json",json.dumps(meta))
            for frame in range(total):
                ok, image = capture.read()
                if not ok: raise ValueError(f"Missing frame {frame} from {source}")
                if frame%INTERVAL == 0:
                    ok, data = cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,96])
                    if not ok: raise ValueError("Color encoding failed.")
                    out.writestr(f"color/{frame}.jpg",data.tobytes())
                gray = cv.cvtColor(cv.resize(image,(1280,720),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                # The motion image needs repeatable edges. Gauge grain over the
                # whole picture, leaving the full-resolution color samples intact.
                residual = cv.absdiff(gray,cv.medianBlur(gray,3))
                grain = float(np.median(residual[::8,::8]))
                if grain >= 3:
                    sigma = min(1.65,max(.55,grain/11))
                    gray = cv.GaussianBlur(gray,(0,0),sigma)
                ok, data = cv.imencode(".jpg",gray,[cv.IMWRITE_JPEG_QUALITY,90])
                if not ok: raise ValueError("Grayscale encoding failed.")
                out.writestr(f"gray/{frame}.jpg",data.tobytes())
        os.replace(tmp.name,destination)
        print(destination,total,flush=True)
    finally:
        capture.release()
        Path(tmp.name).unlink(missing_ok=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    samples_dir = parser.parse_args().samples_dir
    cv.setNumThreads(1)
    for path in sorted((samples_dir / "originals").glob("VideoTest*.mp4")):
        build(path, samples_dir / "pixels" / (path.stem + ".zip"))
