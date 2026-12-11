# Run Video Review Studio on Windows

1. Install 64-bit Python 3.12. Clone the repository and save `Video-Review-Assets.zip` beside `run_review.py`.
2. Open PowerShell in the repository folder and run:

```powershell
tar.exe -xf .\Video-Review-Assets.zip
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_review.py --open
```

The archive creates `.local/models/` and `.local/samples/`. It includes both assignment recordings, the matching playback copies and source-frame indexes, and two library examples. Keep these paths under the repository root. If you extract elsewhere, pass `--models-dir` and `--samples-dir` with the paths to those two directories.

Open [the local dashboard](http://127.0.0.1:8877/). **Assignments** has both recordings. **Test videos** has the library and upload button. For a quick upload check, select `.local/samples/library/mini-orbit.mp4`. Under **Live webcam**, select **Start webcam** and allow camera access.

For the automated browser check, install `playwright` and run `python -m playwright install chromium` using the test environment. Then run:

```powershell
python tests/browser_smoke.py --library-clip "DJI Mini 2 close-up" --upload .local/samples/library/mini-orbit.mp4 --camera .local/fixtures/mini-orbit.y4m
```

The assignment recordings are supplied separately from the public source repository. See `ASSET-CREDITS.md` and `SHA256SUMS.txt` inside the archive.
