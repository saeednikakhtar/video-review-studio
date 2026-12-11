"""Run the local dashboard with a regular or embedded Python installation."""

from pathlib import Path
import sys

if __name__ == "__main__":
    # Embedded Python can search the directory containing its own executable first.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from video_review.live_server import main

    main()
