"""Application configuration and workspace paths."""

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"

DEFAULT_MAX_PREVIEW_WIDTH = 640
FFMPEG_BIN = shutil.which("ffmpeg") or "ffmpeg"


def ensure_data_dirs() -> None:
    """Create upload and output directories if they do not exist."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


ensure_data_dirs()
