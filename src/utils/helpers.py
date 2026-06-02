"""Shared utility / helper functions."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import numpy as np


# ── Risk Band ───────────────────────────────────────────────────────────────

def probability_to_risk_band(prob: float) -> str:
    """Convert default probability to Low / Medium / High band."""
    if prob < 0.30:
        return "Low"
    elif prob < 0.60:
        return "Medium"
    return "High"


def risk_band_color(band: str) -> str:
    """Return hex color for risk band (used in UI)."""
    return {"Low": "#27ae60", "Medium": "#f39c12", "High": "#e74c3c"}.get(band, "#7f8c8d")


# ── DataFrame Helpers ────────────────────────────────────────────────────────

def memory_reduce(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to reduce memory footprint."""
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing values per column."""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    return (
        pd.DataFrame({"missing_count": missing, "missing_pct": pct})
        .query("missing_count > 0")
        .sort_values("missing_pct", ascending=False)
    )


# ── JSON / Text Helpers ──────────────────────────────────────────────────────

def extract_json_block(text: str) -> dict | list | None:
    """Extract the first JSON object or array from a string."""
    match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if match:
        text = match.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find { ... } anywhere
        brace_match = re.search(r"\{[\s\S]+\}", text)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except Exception:
                pass
    return None


def truncate_text(text: str, max_chars: int = 500) -> str:
    """Truncate text to max_chars, appending ellipsis if needed."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


# ── Numpy compat ─────────────────────────────────────────────────────────────

def numpy_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to Python-native for JSON serialisation."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: numpy_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [numpy_safe(i) for i in obj]
    return obj