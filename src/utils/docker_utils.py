"""Docker & data path utilities — resolve paths correctly inside/outside container."""

import os
from pathlib import Path


def is_running_in_docker() -> bool:
    """Detect if we are inside a Docker container."""
    return Path("/.dockerenv").exists() or os.getenv("RUNNING_IN_DOCKER", "") == "1"


def resolve_data_dir() -> Path:
    """Return the absolute path to the data directory."""
    env_path = os.getenv("DATA_DIR")
    if env_path:
        return Path(env_path)
    # Fallback: project root / data
    return Path(__file__).resolve().parents[3] / "data"


def resolve_models_dir() -> Path:
    """Return the absolute path to the models directory."""
    model_path = os.getenv("MODEL_PATH", "models/credit_risk_model.joblib")
    return Path(model_path).parent


def ensure_dirs() -> None:
    """Create required directories if they don't exist (for local dev)."""
    for d in [resolve_data_dir(), resolve_models_dir()]:
        d.mkdir(parents=True, exist_ok=True)