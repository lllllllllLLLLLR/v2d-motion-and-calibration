"""One read-only input location for CPU tools."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get(
    "V2D_DATA_ROOT", Path(__file__).resolve().parent / "video_to_data_challenge"
)).expanduser().resolve()
