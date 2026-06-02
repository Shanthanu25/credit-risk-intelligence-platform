"""
train.py
────────
Train an XGBoost binary classifier on the Home Credit data.

Handles class imbalance with scale_pos_weight + optional SMOTE.
Saves the trained model AND preprocessor as joblib artifacts.

Run
---
    python -m src.ml.train                  # full dataset
    python -m src.ml.train --sample 0.2    # quick dev run on 20 % data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

from src.data.loader import DataLoader
from src.data.preprocessor import Preprocessor
from src.utils.config import config
from src.utils.logger import get_logger
from src.utils.docker_utils import ensure_dirs

logger = get_logger(__name__)


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """XGBoost's native imbalance handler: (neg / pos)."""
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    ratio = neg / pos
    logger.info(f"Class ratio (neg/pos): {ratio:.2f}  →  scale_pos_weight={ratio:.2f}")
    return float(ratio)


def train(sample_frac: float | None = None) -> dict:
    """
    Full training pipeline.

    Returns
    -------
    dict
        Evaluation metrics on the hold-out test set.
    """
    ensure_dirs()

    # ── 1. Load data ────────────────────────────────────────────────────────
    loader = DataLoader()
    df = loader.load_main(sample_frac=sample_frac)

    if config.TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{config.TARGET_COLUMN}' not found in dataset.")

    y = df[config.TARGET_COLUMN].to_numpy()
    neg = int(np.count_nonzero(y == 0))
    pos = int(np.count_nonzero(y == 1))
    logger.info(f"Target distribution – 0: {neg:,}  1: {pos:,}")

    # ── 2. Preprocess ───────────────────────────────────────────────────────
    preprocessor = Preprocessor()
    X = preprocessor.fit_transform(df)
    logger.info(f"Feature matrix shape: {X.shape}")

    # ── 3. Train / test split ───────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    # ── 4. Model ─────────────────────────────────────────────────────────────
    spw = compute_scale_pos_weight(y_train)

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",          # fast histogram method
    )

    logger.info("Training XGBoost …")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # ── 5. Evaluate ─────────────────────────────────────────────────────────
    y_prob = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    best_iter = model.best_iteration

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "best_iteration": best_iter,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "n_features": int(X.shape[1]),
    }
    logger.info(f"ROC-AUC: {roc_auc:.4f}  |  PR-AUC: {pr_auc:.4f}")

    # ── 6. Save artifacts ───────────────────────────────────────────────────
    model_path = str(config.MODEL_PATH)
    prep_path = str(config.PREPROCESSOR_PATH)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    preprocessor.save(prep_path)

    logger.info(f"Model saved  → {model_path}")
    logger.info(f"Preprocessor → {prep_path}")

    return metrics


# ── Feature importance helper ────────────────────────────────────────────────

def get_feature_importance(top_n: int = 20) -> pd.DataFrame:
    """Load saved model and return top-N feature importances."""
    model: XGBClassifier = joblib.load(str(config.MODEL_PATH))
    prep: Preprocessor = Preprocessor.load(str(config.PREPROCESSOR_PATH))

    feature_names = prep.get_feature_names()
    importances = model.feature_importances_

    fi = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return fi


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train credit risk model")
    parser.add_argument("--sample", type=float, default=None, help="Sample fraction for dev mode")
    args = parser.parse_args()

    metrics = train(sample_frac=args.sample)
    print("\n── Evaluation Metrics ──────────────────────")
    for k, v in metrics.items():
        print(f"  {k}: {v}")