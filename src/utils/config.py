"""Application-wide configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", "data"))
    MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", "models/credit_risk_model.joblib"))
    PREPROCESSOR_PATH: Path = Path(
        os.getenv("PREPROCESSOR_PATH", "models/preprocessor.joblib")
    )

    # ── LLM (FREE — Ollama local or rule-based fallback) ───────────────────
    # Options: "ollama" | "rule_based"
    LLM_BACKEND: str = os.getenv("LLM_BACKEND", "ollama")

    # Ollama settings (free, runs locally)
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    # Preferred model — falls back automatically if not available
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    OLLAMA_FALLBACK_MODELS: list = ["llama3.2", "llama3", "mistral", "llama2", "phi3", "gemma2"]

    # ── ML ─────────────────────────────────────────────────────────────────
    TARGET_COLUMN: str = "TARGET"
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2

    RISK_LOW_THRESHOLD: float = 0.30
    RISK_HIGH_THRESHOLD: float = 0.60

    # ── Primary CSV filenames ───────────────────────────────────────────────
    APPLICATION_TRAIN: str = "application_train.csv"
    APPLICATION_TEST: str = "application_test.csv"
    BUREAU: str = "bureau.csv"
    PREVIOUS_APPLICATION: str = "previous_application.csv"

    APP_TITLE: str = "Credit Risk Intelligence Platform"

    @classmethod
    def data_path(cls, filename: str) -> Path:
        return cls.DATA_DIR / filename

    @classmethod
    def validate(cls) -> None:
        pass  # No paid API required


config = Config()