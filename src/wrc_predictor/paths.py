"""Central path constants."""

from pathlib import Path

# src/wrc_predictor/paths.py -> repo root (works with the editable install of uv)
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "config.yaml"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TABLES_DIR = DATA_DIR / "tables"
OUTPUT_DIR = ROOT / "output"
README_PATH = ROOT / "README.md"
