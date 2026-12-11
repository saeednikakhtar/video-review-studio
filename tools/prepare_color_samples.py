"""Prepare regularly spaced, unannotated color images for file playback."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_STORED

import cv2 as cv

from video_review import SAMPLES_DIR
from video_review.video_io import open_video

def build(source, destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    capture = open_video(source)
    interval = max(1,round(capture.get(cv.CAP_PROP_FPS)/5))
    count = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    temp = NamedTemporaryFile(dir=destination.parent,suffix=".tmp",delete=False)
    temp.close()
    try:
        with ZipFile(temp.name,"w",compression=ZIP_STORED) as out:
            out.writestr("source.json",json.dumps({"frames":count,"interval":interval,"bytes":source.stat().st_size}))
            for index in range(count):
                if not capture.grab():
                    raise ValueError(f"{source.name} ended at frame {index}")
                if index%interval:
                    continue
                ok,image = capture.retrieve()
                if not ok:
                    raise ValueError(f"{source.name} could not decode frame {index}")
                ok,data = cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,94])
                if not ok:
                    raise ValueError(f"Unable to encode frame {index}")
                out.writestr(f"{index}.jpg",data.tobytes())
        os.replace(temp.name,destination)
        print(destination.name, (count+interval-1)//interval,flush=True)
    finally:
        capture.release()
        Path(temp.name).unlink(missing_ok=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    samples_dir = parser.parse_args().samples_dir
    cv.setNumThreads(1)
    for path in sorted((samples_dir / "originals").glob("VideoTest*.mp4")):
        build(path, samples_dir / "pixels" / (path.stem + "-color.zip"))
