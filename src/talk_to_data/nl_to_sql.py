"""
nl_to_sql.py
────────────
Converts natural-language questions to SQL.

Backend options (all FREE, no paid API):
  1. Ollama  — local LLM (llama3.2 / mistral / phi3 etc.)
              Install: https://ollama.com  then: ollama pull llama3.2
  2. Rule-based — zero-dependency keyword parser, always works offline

Auto-detection order:
  • If Ollama is reachable  → use Ollama LLM
  • Otherwise               → use rule-based engine

Usage
-----
    from src.talk_to_data.nl_to_sql import NLToSQL
    nl = NLToSQL()
    result = nl.convert("What is the default rate by gender?")
    # → {'sql': 'SELECT ...', 'explanation': '...', 'valid': True}
"""

from __future__ import annotations

import re
import json
import urllib.request
import urllib.error
from typing import Optional

from src.talk_to_data.prompt_templates import (
    NL_TO_SQL_SYSTEM,
    build_nl_to_sql_prompt,
    RESULT_EXPLAIN_SYSTEM,
    build_result_explain_prompt,
    SHAP_EXPLAIN_SYSTEM,
    build_shap_explain_prompt,
)
from src.utils.config import config
from src.utils.helpers import extract_json_block
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DANGEROUS = re.compile(
    r"\b(drop|delete|insert|update|alter|create|truncate|exec)\b", re.IGNORECASE
)


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based NL→SQL (zero dependencies, works offline)
# ═══════════════════════════════════════════════════════════════════════════

class RuleBasedNLSQL:
    """
    Keyword-matching NL→SQL engine.
    Covers the 10+ most common analytics questions on the Home Credit dataset.
    No LLM required — works 100% offline.
    """

    # Each entry: (keyword_set, sql_template, explanation)
    _RULES: list[tuple[set, str, str]] = [
        (
            {"default rate", "default", "rate", "gender"},
            "SELECT CODE_GENDER, ROUND(AVG(TARGET)*100, 2) AS default_rate_pct, COUNT(*) AS total "
            "FROM applications GROUP BY CODE_GENDER ORDER BY default_rate_pct DESC",
            "Default rate (%) grouped by gender.",
        ),
        (
            {"default rate", "education"},
            "SELECT NAME_EDUCATION_TYPE, ROUND(AVG(TARGET)*100, 2) AS default_rate_pct, COUNT(*) AS total "
            "FROM applications GROUP BY NAME_EDUCATION_TYPE ORDER BY default_rate_pct DESC",
            "Default rate (%) grouped by education level.",
        ),
        (
            {"default rate", "income type", "income"},
            "SELECT NAME_INCOME_TYPE, ROUND(AVG(TARGET)*100, 2) AS default_rate_pct, COUNT(*) AS total "
            "FROM applications GROUP BY NAME_INCOME_TYPE ORDER BY default_rate_pct DESC",
            "Default rate (%) grouped by income type.",
        ),
        (
            {"occupation", "default"},
            "SELECT OCCUPATION_TYPE, ROUND(AVG(TARGET)*100, 2) AS default_rate_pct, COUNT(*) AS total "
            "FROM applications WHERE OCCUPATION_TYPE IS NOT NULL "
            "GROUP BY OCCUPATION_TYPE ORDER BY default_rate_pct DESC LIMIT 10",
            "Top occupations by default rate.",
        ),
        (
            {"average income", "avg income", "mean income", "defaulter", "default"},
            "SELECT CASE WHEN TARGET=1 THEN 'Defaulted' ELSE 'Repaid' END AS status, "
            "ROUND(AVG(AMT_INCOME_TOTAL), 0) AS avg_income, COUNT(*) AS total "
            "FROM applications GROUP BY TARGET",
            "Average income for defaulters vs non-defaulters.",
        ),
        (
            {"average income", "avg income"},
            "SELECT ROUND(AVG(AMT_INCOME_TOTAL), 0) AS avg_income FROM applications",
            "Average annual income of all applicants.",
        ),
        (
            {"total", "count", "applicant", "how many"},
            "SELECT COUNT(*) AS total_applicants, "
            "SUM(TARGET) AS total_defaults, "
            "ROUND(AVG(TARGET)*100, 2) AS overall_default_rate_pct FROM applications",
            "Total applicants, defaults, and overall default rate.",
        ),
        (
            {"loan amount", "credit", "contract type"},
            "SELECT NAME_CONTRACT_TYPE, ROUND(AVG(AMT_CREDIT), 0) AS avg_loan_amount, "
            "COUNT(*) AS total FROM applications GROUP BY NAME_CONTRACT_TYPE",
            "Average loan amount by contract type.",
        ),
        (
            {"loan amount", "credit", "average", "avg"},
            "SELECT ROUND(AVG(AMT_CREDIT), 0) AS avg_loan_amount, "
            "ROUND(MIN(AMT_CREDIT), 0) AS min_loan, "
            "ROUND(MAX(AMT_CREDIT), 0) AS max_loan FROM applications",
            "Summary statistics for loan amounts.",
        ),
        (
            {"children", "child"},
            "SELECT CNT_CHILDREN, COUNT(*) AS applicant_count, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct "
            "FROM applications GROUP BY CNT_CHILDREN ORDER BY CNT_CHILDREN",
            "Applicant count and default rate by number of children.",
        ),
        (
            {"car", "own car", "vehicle"},
            "SELECT FLAG_OWN_CAR, COUNT(*) AS total, "
            "SUM(TARGET) AS defaults, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct "
            "FROM applications GROUP BY FLAG_OWN_CAR",
            "Default rate for applicants who own a car vs those who don't.",
        ),
        (
            {"realty", "property", "house", "own house"},
            "SELECT FLAG_OWN_REALTY, COUNT(*) AS total, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct "
            "FROM applications GROUP BY FLAG_OWN_REALTY",
            "Default rate by property ownership.",
        ),
        (
            {"family", "marital", "married", "single"},
            "SELECT NAME_FAMILY_STATUS, COUNT(*) AS total, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct "
            "FROM applications GROUP BY NAME_FAMILY_STATUS ORDER BY default_rate_pct DESC",
            "Default rate grouped by family/marital status.",
        ),
        (
            {"external score", "ext_source", "credit score"},
            "SELECT "
            "ROUND(AVG(EXT_SOURCE_1), 3) AS avg_ext1, "
            "ROUND(AVG(EXT_SOURCE_2), 3) AS avg_ext2, "
            "ROUND(AVG(EXT_SOURCE_3), 3) AS avg_ext3 "
            "FROM applications",
            "Average external credit scores across all applicants.",
        ),
        (
            {"age", "young", "old", "birth"},
            "SELECT "
            "CASE "
            "  WHEN ABS(DAYS_BIRTH)/365 < 30 THEN 'Under 30' "
            "  WHEN ABS(DAYS_BIRTH)/365 < 40 THEN '30-40' "
            "  WHEN ABS(DAYS_BIRTH)/365 < 50 THEN '40-50' "
            "  ELSE '50+' END AS age_group, "
            "COUNT(*) AS total, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct "
            "FROM applications GROUP BY age_group ORDER BY age_group",
            "Default rate grouped by age bracket.",
        ),
        (
            {"high risk", "risk", "top", "worst"},
            "SELECT NAME_INCOME_TYPE, NAME_EDUCATION_TYPE, "
            "ROUND(AVG(TARGET)*100, 2) AS default_rate_pct, COUNT(*) AS total "
            "FROM applications "
            "GROUP BY NAME_INCOME_TYPE, NAME_EDUCATION_TYPE "
            "HAVING total >= 50 "
            "ORDER BY default_rate_pct DESC LIMIT 10",
            "Top 10 income-type / education combinations by default rate.",
        ),
    ]

    def convert(self, question: str) -> dict:
        q_lower = question.lower()
        q_words = set(re.findall(r"\w+", q_lower))

        best_score = 0
        best_rule = None

        for keywords, sql, explanation in self._RULES:
            # Score = number of keyword tokens matched
            score = sum(
                1 for kw in keywords
                if kw in q_lower or all(w in q_words for w in kw.split())
            )
            if score > best_score:
                best_score = score
                best_rule = (sql, explanation)

        if best_rule and best_score >= 1:
            sql, explanation = best_rule
            return {"sql": sql, "explanation": explanation, "valid": True, "error": ""}

        # Generic fallback
        return {
            "sql": (
                "SELECT CODE_GENDER, ROUND(AVG(TARGET)*100,2) AS default_rate_pct, "
                "COUNT(*) AS total FROM applications GROUP BY CODE_GENDER"
            ),
            "explanation": (
                "Could not match your question to a specific query. "
                "Showing default rate by gender as a fallback. "
                "Try: 'default rate by education', 'average income', 'loan amount by contract type'."
            ),
            "valid": True,
            "error": "",
        }

    def explain_result(self, question: str, sql: str, result_json: str) -> str:
        """Generate a simple insight without any LLM."""
        try:
            data = json.loads(result_json)
            if not data:
                return "The query returned no results."

            # Build a simple templated insight
            cols = list(data[0].keys())
            n_rows = len(data)

            # Find highest-value row if numeric column present
            numeric_cols = [c for c in cols if isinstance(data[0].get(c), (int, float))]
            if numeric_cols and len(data) > 1:
                val_col = numeric_cols[0]
                sorted_data = sorted(data, key=lambda r: r.get(val_col, 0), reverse=True)
                top = sorted_data[0]
                cat_col = [c for c in cols if c != val_col]
                cat_label = f"{cat_col[0]}={top[cat_col[0]]}" if cat_col else "top group"
                return (
                    f"The query returned {n_rows} groups. "
                    f"The highest {val_col} belongs to {cat_label} "
                    f"with a value of {top[val_col]}. "
                    f"This highlights the segment most relevant to your question about: {question[:60]}."
                )
            return f"Query returned {n_rows} rows covering: {', '.join(cols)}."
        except Exception:
            return "Query executed successfully."

    def explain_shap(self, risk_band: str, probability: float, top_features: list) -> str:
        """Rule-based SHAP explanation — no LLM needed."""
        risk_drivers = [f for f in top_features if f["shap_value"] > 0][:3]
        protectors = [f for f in top_features if f["shap_value"] < 0][:2]

        parts = [
            f"This applicant has been assessed as {risk_band} risk "
            f"with a {probability:.1%} probability of default."
        ]
        if risk_drivers:
            names = ", ".join(f["feature"] for f in risk_drivers)
            parts.append(f"The main factors increasing risk are: {names}.")
        if protectors:
            names = ", ".join(f["feature"] for f in protectors)
            parts.append(f"Factors working in the applicant's favour: {names}.")
        if risk_band == "High":
            parts.append(
                "Consider requesting additional documentation or a co-applicant."
            )
        elif risk_band == "Low":
            parts.append("The applicant profile appears financially stable.")
        return " ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# Ollama LLM backend (free, local)
# ═══════════════════════════════════════════════════════════════════════════

class OllamaNLSQL:
    """Use a locally-running Ollama LLM for NL→SQL and explanations."""

    def __init__(self, host: str, model: str):
        self.host = host.rstrip("/")
        self.model = model
        logger.info(f"OllamaNLSQL initialised: {self.host}  model={self.model}")

    def _call(self, system: str, user: str, max_tokens: int = 512) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.1},
        }).encode()

        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode())
                return result["message"]["content"].strip()
        except Exception as e:
            raise RuntimeError(f"Ollama call failed: {e}")

    def convert(self, question: str) -> dict:
        prompt = build_nl_to_sql_prompt(question)
        try:
            raw = self._call(NL_TO_SQL_SYSTEM, prompt)
            logger.debug(f"Ollama raw: {raw[:200]}")
        except RuntimeError as e:
            logger.warning(f"Ollama NL->SQL failed, falling back to rule-based engine: {e}")
            return RuleBasedNLSQL().convert(question)

        parsed = extract_json_block(raw)
        if not parsed or "sql" not in parsed:
            # retry with stricter instruction
            try:
                raw = self._call(
                    NL_TO_SQL_SYSTEM,
                    prompt + "\n\nIMPORTANT: Reply ONLY with a JSON object, nothing else.",
                )
                parsed = extract_json_block(raw)
            except RuntimeError as e:
                logger.warning(f"Ollama retry failed, falling back to rule-based engine: {e}")
                return RuleBasedNLSQL().convert(question)

        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}

        if not parsed or "sql" not in parsed:
            logger.warning("Ollama returned invalid JSON; falling back to rule-based engine.")
            return RuleBasedNLSQL().convert(question)

        sql = parsed["sql"].strip()
        if _DANGEROUS.search(sql):
            return {"sql": "", "explanation": "", "valid": False,
                    "error": "Generated SQL contains forbidden keywords."}

        return {
            "sql": sql,
            "explanation": parsed.get("explanation", ""),
            "valid": True,
            "error": "",
        }

    def explain_result(self, question: str, sql: str, result_json: str) -> str:
        prompt = build_result_explain_prompt(question, sql, result_json)
        try:
            return self._call(RESULT_EXPLAIN_SYSTEM, prompt, max_tokens=200)
        except Exception as e:
            logger.warning(f"explain_result failed: {e}")
            return "Unable to generate insight."

    def explain_shap(self, risk_band: str, probability: float, top_features: list) -> str:
        prompt = build_shap_explain_prompt(risk_band, probability, top_features)
        try:
            return self._call(SHAP_EXPLAIN_SYSTEM, prompt, max_tokens=250)
        except Exception as e:
            logger.warning(f"explain_shap failed: {e}")
            return RuleBasedNLSQL().explain_shap(risk_band, probability, top_features)


# ═══════════════════════════════════════════════════════════════════════════
# Auto-selecting facade
# ═══════════════════════════════════════════════════════════════════════════

def _ollama_available(host: str, model: str) -> Optional[str]:
    """
    Check if Ollama is running and find the best available model.
    Returns the model name to use, or None if Ollama is unreachable.
    """
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            available = [m["name"].split(":")[0] for m in data.get("models", [])]
            logger.info(f"Ollama running. Available models: {available}")

            # Try preferred model first, then fallbacks
            candidates = [model] + config.OLLAMA_FALLBACK_MODELS
            for candidate in candidates:
                if candidate in available:
                    logger.info(f"Using Ollama model: {candidate}")
                    return candidate

            # If any model is available, use the first one
            if available:
                logger.info(f"Using first available Ollama model: {available[0]}")
                return available[0]

            logger.warning("Ollama running but no models pulled yet.")
            return None
    except Exception as e:
        logger.info(f"Ollama not reachable ({e}) — using rule-based engine.")
        return None


class NLToSQL:
    """
    Facade that auto-selects the best available free backend:
      1. Ollama (local LLM) — if running
      2. Rule-based engine  — always works, zero setup
    """

    def __init__(self):
        self._backend = self._init_backend()

    def _init_backend(self):
        if config.LLM_BACKEND == "rule_based":
            logger.info("LLM_BACKEND=rule_based — using rule-based engine.")
            return RuleBasedNLSQL()

        # Try Ollama
        model = _ollama_available(config.OLLAMA_HOST, config.OLLAMA_MODEL)
        if model:
            return OllamaNLSQL(host=config.OLLAMA_HOST, model=model)

        # Fallback
        logger.info("Falling back to rule-based NL→SQL engine.")
        return RuleBasedNLSQL()

    @property
    def backend_name(self) -> str:
        if isinstance(self._backend, OllamaNLSQL):
            return f"Ollama ({self._backend.model})"
        return "Rule-Based Engine"

    def convert(self, question: str) -> dict:
        return self._backend.convert(question)

    def explain_result(self, question: str, sql: str, result_json: str) -> str:
        return self._backend.explain_result(question, sql, result_json)

    def explain_shap(self, risk_band: str, probability: float, top_features: list) -> str:
        return self._backend.explain_shap(risk_band, probability, top_features)