"""
predict.py
──────────
Inference and risk scoring for single applicants or batch DataFrames.

Usage
-----
    from src.ml.predict import Predictor
    predictor = Predictor()

    # Single applicant dict
    result = predictor.predict_single(applicant_data_dict)
    print(result)  # {'probability': 0.23, 'risk_band': 'Low', 'risk_score': 77}

    # Batch DataFrame (application_test.csv)
    predictions_df = predictor.predict_batch(df_test)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import joblib

from src.data.preprocessor import Preprocessor
from src.utils.config import config
from src.utils.helpers import probability_to_risk_band
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Predictor:
    """Loads saved artifacts and provides predict methods."""

    def __init__(
        self,
        model_path: str | None = None,
        preprocessor_path: str | None = None,
    ):
        self.model_path = model_path or str(config.MODEL_PATH)
        self.preprocessor_path = preprocessor_path or str(config.PREPROCESSOR_PATH)
        self._model = None
        self._preprocessor = None

    # ── Lazy loading ─────────────────────────────────────────────────────────

    @property
    def model(self):
        if self._model is None:
            logger.info(f"Loading model from {self.model_path}")
            self._model = joblib.load(self.model_path)
        return self._model

    @property
    def preprocessor(self) -> Preprocessor:
        if self._preprocessor is None:
            logger.info(f"Loading preprocessor from {self.preprocessor_path}")
            self._preprocessor = Preprocessor.load(self.preprocessor_path)
        return self._preprocessor

    def is_ready(self) -> bool:
        """Check if model artifacts exist on disk."""
        import os
        return os.path.exists(self.model_path) and os.path.exists(self.preprocessor_path)

    # ── Core prediction ──────────────────────────────────────────────────────

    def _prob_to_score(self, prob: float) -> int:
        """Convert default probability to a 0–100 risk score (higher = more risky)."""
        return int(round(prob * 100))

    def predict_single(self, applicant: dict[str, Any]) -> dict[str, Any]:
        """
        Predict default risk for a single applicant.

        Parameters
        ----------
        applicant : dict
            Feature values keyed by column name.

        Returns
        -------
        dict with keys:
            probability  – float [0,1] probability of default
            risk_score   – int  [0,100]
            risk_band    – str  'Low' | 'Medium' | 'High'
        """
        df = pd.DataFrame([applicant])
        X = self.preprocessor.transform(df)
        prob = float(self.model.predict_proba(X)[0, 1])
        return {
            "probability": round(prob, 4),
            "risk_score": self._prob_to_score(prob),
            "risk_band": probability_to_risk_band(prob),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict for an entire DataFrame.

        Returns the input df with three additional columns:
            DEFAULT_PROBABILITY, RISK_SCORE, RISK_BAND
        """
        X = self.preprocessor.transform(df)
        probs = self.model.predict_proba(X)[:, 1]
        result = df.copy()
        result["DEFAULT_PROBABILITY"] = probs.round(4)
        result["RISK_SCORE"] = (probs * 100).round(0).astype(int)
        result["RISK_BAND"] = [probability_to_risk_band(p) for p in probs]
        return result