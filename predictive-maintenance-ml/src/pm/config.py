# Centralized configuration for paths, time windows, and splits.
# Exposes two instances used elsewhere: `paths` and `cfg`.

from dataclasses import dataclass
from pathlib import Path
import os

@dataclass
class Paths:
    """Filesystem locations for raw, processed data and models."""
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    raw_dir: Path = Path(os.getenv("RAW_DIR", str(Path(data_dir) / "raw")))
    processed_dir: Path = Path(os.getenv("PROCESSED_DIR", str(Path(data_dir) / "processed")))
    models_dir: Path = Path(os.getenv("MODELS_DIR", "models"))

@dataclass
class TrainingConfig:
    """Core ML settings used by dataset building and labeling."""
    # Base frequency for the machine-time grid
    freq: str = "1H"

    # Rolling windows (in hours)
    telemetry_windows: tuple[int, ...] = (3, 6, 24)
    error_windows: tuple[int, ...] = (6, 24)

    # Labeling horizon and lead time (in hours)
    horizon_hours: int = 24
    lead_hours: int = 3

    # Temporal split cutoffs (adjust to your data)
    train_end: str = "2015-09-30 23:00:00"
    valid_end: str = "2015-11-30 23:00:00"

# Instances imported by other modules
paths = Paths()
cfg = TrainingConfig()

# Ensure output directories exist so downstream scripts don't fail
paths.processed_dir.mkdir(parents=True, exist_ok=True)
(paths.models_dir / "latest").mkdir(parents=True, exist_ok=True)