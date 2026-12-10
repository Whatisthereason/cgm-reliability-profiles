"""Folder locations of the repository. The raw data folder can be set with the variable CGM_DATA_ROOT."""
import os
from pathlib import Path

# ROOT is the repository folder; correct for a source checkout or an editable install (uv sync)
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = Path(os.environ["CGM_DATA_ROOT"]) if os.environ.get("CGM_DATA_ROOT") else ROOT / "data" / "raw"
DATA_DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"
LOCAL = RESULTS / "local"  # person-level outputs; never published
