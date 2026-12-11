"""Local video playback, detection, and tracking."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = PROJECT_ROOT / ".local"
SAMPLES_DIR = LOCAL_DATA / "samples"
MODEL_DIR = LOCAL_DATA / "models"
