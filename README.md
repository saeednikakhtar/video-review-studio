# Video Review Studio

A local dashboard for detecting and tracking drones and passenger cars. Assignment recordings, library videos, uploaded clips, and webcam frames use the same detector.

**Project author** Saeed Nikakhtar · [Saeed@robtk.ru](mailto:Saeed@robtk.ru)

## Run on Windows

For the separate asset archive and installation steps, see [Asset setup](ASSET-SETUP.md).
The repository includes a small [drone clip](examples/mini-orbit.mp4) for a quick upload check.

The prepared workstation copy starts with `Start-Video-Review.cmd`. For a new checkout, use 64-bit Python 3.12 and place the supplied model files in `.local/models/` and the supplied clips in `.local/samples/`. The directories may point to existing files. The model directory needs the ONNX files and the CLIP prompt arrays. In the samples directory, keep the full-resolution recordings in `originals/`, the playback copies at the top level, and the library videos and their `index.json` in `library/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_review.py --open
```

The dashboard opens at `http://127.0.0.1:8877/`. Use `--samples-dir` and `--models-dir` to point to a different location. Keep the optional source-frame indexes in `pixels/` inside the samples directory. They contain source images and frame metadata so the detector can examine the original frames while the browser plays a smaller playback copy.

## Project layout

| Path | Purpose |
| --- | --- |
| `run_review.py` | Starts the local HTTP server |
| `video_review/` | Shared detector, tracking, recording windows and local HTTP routes |
| `web/` | Assignment player, test library, webcam page and tracking worker |
| `models/` | Model manifest, prompt descriptions and upstream license notices |
| `tools/` | Source-frame index generation and evaluation helpers |
| `tests/` | Browser test covering the normal user flow |

Playback uses the browser's video clock. For the assignment clips the server analyzes short windows of source frames and returns boxes keyed by frame number. Uploads and webcam capture send current images to the same detector, and the browser worker tracks boxes between measurements.

## Verify the dashboard

With the server running, install Playwright in the Python environment used for testing, then run `python -m playwright install chromium`. The test needs a supported drone clip and a Y4M recording to simulate camera input.

```powershell
python tests/browser_smoke.py --upload path/to/clip.mp4 --camera path/to/camera.y4m
```

See [model and library credits](CREDITS.md).
