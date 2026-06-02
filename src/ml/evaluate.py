"""
evaluate.py
───────────
Model evaluation utilities: metrics, SHAP explainability, decision rules.

Usage
-----
    from src.ml.evaluate import Evaluator
    ev = Evaluator()

    # SHAP for a single applicant dict
    shap_result = ev.explain_single(applicant_dict)
    # → {'shap_values': [...], 'feature_names': [...], 'base_value': 0.08, ...}

    # Decision rules from the model
    rules = ev.derive_rules()
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import joblib
import shap

from src.data.preprocessor import Preprocessor
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """Wraps model + preprocessor for evaluation and explainability."""

    def __init__(self):
        self._model = None
        self._preprocessor = None
        self._explainer = None

    @property
    def model(self):
        if self._model is None:
            self._model = joblib.load(str(config.MODEL_PATH))
        return self._model

    @property
    def preprocessor(self) -> Preprocessor:
        if self._preprocessor is None:
            self._preprocessor = Preprocessor.load(str(config.PREPROCESSOR_PATH))
        return self._preprocessor

    @property
    def explainer(self) -> shap.TreeExplainer:
        if self._explainer is None:
            logger.info("Building SHAP TreeExplainer …")
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    # ── Single-applicant SHAP ─────────────────────────────────────────────

    def explain_single(
        self, applicant: dict[str, Any], top_n: int = 10
    ) -> dict[str, Any]:
        """
        Compute SHAP values for one applicant.

        Returns
        -------
        dict:
            base_value      – model's global expected output (log-odds)
            prediction_prob – scalar probability of default
            top_features    – list of dicts {feature, shap_value, direction}
            all_shap        – full array of shap values
            feature_names   – full feature name list
        """
        df = pd.DataFrame([applicant])
        X = self.preprocessor.transform(df)

        shap_values = self.explainer.shap_values(X)
        # For binary XGBoost, shap_values is shape (1, n_features)
        sv = shap_values[0] if shap_values.ndim == 2 else shap_values

        base_value = float(self.explainer.expected_value)
        # Convert log-odds → probability
        prediction_prob = float(self.model.predict_proba(X)[0, 1])

        feature_names = self.preprocessor.get_feature_names()
        df_shap = pd.DataFrame(
            {"feature": feature_names, "shap_value": sv}
        ).assign(abs_shap=lambda d: d["shap_value"].abs())
        df_shap = df_shap.sort_values("abs_shap", ascending=False).head(top_n)

        top_features = []
        for _, row in df_shap.iterrows():
            top_features.append(
                {
                    "feature": row["feature"],
                    "shap_value": round(float(row["shap_value"]), 4),
                    "direction": "increases risk" if row["shap_value"] > 0 else "decreases risk",
                }
            )

        return {
            "base_value": round(base_value, 4),
            "prediction_prob": round(prediction_prob, 4),
            "top_features": top_features,
            "all_shap": sv.tolist(),
            "feature_names": feature_names,
        }

    # ── Global SHAP on a sample ──────────────────────────────────────────

    def global_shap_importance(
        self, X_sample: np.ndarray, top_n: int = 20
    ) -> pd.DataFrame:
        """
        Compute mean |SHAP| importance over a sample.

        Parameters
        ----------
        X_sample : np.ndarray  shape (n_rows, n_features)
        top_n    : int

        Returns
        -------
        pd.DataFrame  columns [feature, mean_abs_shap]
        """
        shap_values = self.explainer.shap_values(X_sample)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]  # positive class

        mean_abs = np.abs(shap_values).mean(axis=0)
        feature_names = self.preprocessor.get_feature_names()
        df = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        return df

    # ── Decision rules ────────────────────────────────────────────────────

    def derive_rules(self) -> list[dict]:
        """
        Extract human-readable business rules from feature importances.

        Uses the top-10 features by gain importance to generate plain-English
        threshold-based rules.
        """
        fi = self.model.get_booster().get_score(importance_type="gain")
        feature_names = self.preprocessor.get_feature_names()

        # Map feature index f0, f1... → actual names
        named_fi = {}
        for k, v in fi.items():
            idx = int(k[1:]) if k.startswith("f") else None
            if idx is not None and idx < len(feature_names):
                named_fi[feature_names[idx]] = v
            else:
                named_fi[k] = v

        top_features = sorted(named_fi.items(), key=lambda x: x[1], reverse=True)[:10]

        rules = []
        rule_templates = {
            "EXT_SOURCE_3": ("EXT_SOURCE_3 < 0.35", "External credit score 3 is very low (< 0.35)"),
            "EXT_SOURCE_2": ("EXT_SOURCE_2 < 0.40", "External credit score 2 is below 0.40"),
            "EXT_SOURCE_1": ("EXT_SOURCE_1 < 0.30", "External credit score 1 is very low"),
            "DAYS_BIRTH": ("DAYS_BIRTH > -10000", "Applicant is relatively young (< 27 years)"),
            "DAYS_EMPLOYED": ("DAYS_EMPLOYED > -365", "Employed for less than 1 year"),
            "AMT_CREDIT": ("AMT_CREDIT > 1_000_000", "Loan amount exceeds ₹10 Lakh"),
            "CREDIT_INCOME_RATIO": ("CREDIT_INCOME_RATIO > 5", "Credit amount is > 5x annual income"),
            "ANNUITY_INCOME_RATIO": ("ANNUITY_INCOME_RATIO > 0.35", "Annuity payment exceeds 35 % of income"),
            "bureau_total_credit_overdue": ("bureau_total_credit_overdue > 0", "Has overdue amounts in bureau history"),
            "prev_refused_count": ("prev_refused_count >= 2", "2+ previous loan applications refused"),
        }

        for feat, importance in top_features:
            if feat in rule_templates:
                condition, description = rule_templates[feat]
                rules.append(
                    {
                        "feature": feat,
                        "rule": condition,
                        "description": description,
                        "importance_gain": round(float(importance), 2),
                        "action": "Flag as HIGH risk",
                    }
                )

        return rules