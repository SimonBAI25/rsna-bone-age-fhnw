"""Resolve the configured data directory for the RSNA Bone Age project."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    """Resolve RSNA_DATA_DIR against the project root, defaulting to data/raw."""
    configured_path = os.environ.get("RSNA_DATA_DIR") or "data/raw"
    return (PROJECT_ROOT / Path(configured_path).expanduser()).resolve()


if __name__ == "__main__":
    print(get_data_dir())
