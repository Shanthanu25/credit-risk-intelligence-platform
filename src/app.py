"""
app.py
──────
Main Streamlit UI for the Credit Risk Intelligence Platform.

Tabs
────
1. 📊 EDA          – Exploratory data analysis with charts
2. 🤖 Risk Predict – Single applicant scoring with SHAP
3. 📋 Rules        – Business rules derived from ML
4. 💬 Talk to Data – NL→SQL chatbot

Run
---
    streamlit run src/app.py
"""

import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from src.utils.config import config
from src.utils.helpers import risk_band_color, probability_to_risk_band
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Intelligence Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border-left: 4px solid #3498db;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Data caching helpers ─────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset …", ttl=3600)
def load_data(sample_frac: float | None = 0.3):
    """Load & cache the main dataset. Uses 30% sample for UI speed."""
    from src.data.loader import DataLoader
    loader = DataLoader()
    try:
        return loader.load_main(sample_frac=sample_frac, include_secondary=True)
    except FileNotFoundError:
        return _demo_data()


def _demo_data(n=5000):
    """Generate synthetic demo data when real CSVs are absent."""
    np.random.seed(42)
    df = pd.DataFrame({
        "SK_ID_CURR": range(n),
        "TARGET": np.random.choice([0, 1], n, p=[0.92, 0.08]),
        "CODE_GENDER": np.random.choice(["M", "F"], n),
        "AMT_INCOME_TOTAL": np.random.lognormal(11.5, 0.5, n),
        "AMT_CREDIT": np.random.lognormal(13, 0.6, n),
        "AMT_ANNUITY": np.random.lognormal(10, 0.5, n),
        "DAYS_BIRTH": -np.random.randint(7000, 25000, n),
        "DAYS_EMPLOYED": np.where(
            np.random.rand(n) > 0.1, -np.random.randint(0, 5000, n), 365243
        ),
        "EXT_SOURCE_1": np.random.beta(3, 3, n),
        "EXT_SOURCE_2": np.random.beta(4, 2, n),
        "EXT_SOURCE_3": np.random.beta(3, 2, n),
        "NAME_EDUCATION_TYPE": np.random.choice(
            ["Secondary / secondary special", "Higher education",
             "Incomplete higher", "Lower secondary"],
            n, p=[0.6, 0.28, 0.08, 0.04]
        ),
        "NAME_INCOME_TYPE": np.random.choice(
            ["Working", "Commercial associate", "Pensioner", "State servant"],
            n, p=[0.5, 0.23, 0.18, 0.09]
        ),
        "NAME_CONTRACT_TYPE": np.random.choice(
            ["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]
        ),
        "OCCUPATION_TYPE": np.random.choice(
            np.asarray(
                ["Laborers", "Core staff", "Managers", "Drivers", None],
                dtype=object
            ),
            n, p=[0.27, 0.18, 0.12, 0.1, 0.33]
        ),
        "CNT_CHILDREN": np.random.poisson(0.5, n),
        "FLAG_OWN_CAR": np.random.choice(["Y", "N"], n),
        "FLAG_OWN_REALTY": np.random.choice(["Y", "N"], n, p=[0.7, 0.3]),
    })
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_3"]:
        df.loc[np.random.rand(n) < 0.2, col] = np.nan
    return df


@st.cache_resource(show_spinner="Loading ML model …")
def get_predictor():
    from src.ml.predict import Predictor
    return Predictor()


@st.cache_resource(show_spinner="Loading evaluator …")
def get_evaluator():
    from src.ml.evaluate import Evaluator
    return Evaluator()


@st.cache_resource(show_spinner="Initialising chatbot …")
def get_nl_sql():
    from src.talk_to_data.nl_to_sql import NLToSQL
    return NLToSQL()  # always succeeds — uses Ollama or rule-based fallback


@st.cache_resource(show_spinner="Building query engine …")
def get_query_runner(_df_hash, df):
    from src.talk_to_data.query_runner import QueryRunner
    return QueryRunner(df)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=60)
    st.markdown("## 🏦 Credit Risk Platform")
    st.markdown("*AI-Powered Default Risk Intelligence*")
    st.divider()

    st.markdown("### ⚙️ Settings")
    use_sample = st.checkbox("Use 30% data sample (faster)", value=True)
    show_raw_sql = st.checkbox("Show generated SQL", value=True)

    st.divider()
    st.markdown("### 📂 Data Status")
    data_dir = config.DATA_DIR
    csv_files = list(Path(str(data_dir)).glob("*.csv")) if Path(str(data_dir)).exists() else []
    if csv_files:
        st.success(f"✅ {len(csv_files)} CSV files found")
        for f in csv_files[:4]:
            st.caption(f"• {f.name}")
    else:
        st.warning("⚠️ No CSVs in /data – using demo data")
        st.caption("Download from Kaggle and mount to /app/data")

    st.divider()
    model_exists = Path(str(config.MODEL_PATH)).exists()
    st.markdown("### 🤖 Model Status")
    if model_exists:
        st.success("✅ Trained model loaded")
    else:
        st.warning("⚠️ No model found")
        st.caption("Run: `python -m src.ml.train`")

    st.divider()
    st.markdown("### 🤖 LLM Backend")
    backend_label = config.LLM_BACKEND.upper()
    if backend_label == "OLLAMA":
        ollama_host = config.OLLAMA_HOST
        try:
            import urllib.request
            urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=2)
            st.success(f"✅ Ollama running")
            st.caption(f"Model: {config.OLLAMA_MODEL}")
        except Exception:
            st.info("ℹ️ Rule-based mode")
            st.caption("Install Ollama for AI answers")
    else:
        st.info("ℹ️ Using rule-based NL→SQL backend")
        st.caption("No paid API required")


# ── Main header ───────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🏦 Credit Risk Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered loan default prediction, explainability, and analytics</div>', unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
sample_frac = 0.3 if use_sample else None
df = load_data(sample_frac=sample_frac)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Exploratory Analysis",
    "🤖 Risk Prediction",
    "📋 Decision Rules",
    "💬 Talk to Data",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 : EDA
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Exploratory Data Analysis")
    st.caption(f"Dataset: {len(df):,} rows × {df.shape[1]} columns")

    # ── KPI row ──────────────────────────────────────────────────────────────
    total = len(df)
    defaults = int(df["TARGET"].sum()) if "TARGET" in df.columns else 0
    default_rate = defaults / total * 100 if total else 0
    avg_income = df["AMT_INCOME_TOTAL"].median() if "AMT_INCOME_TOTAL" in df.columns else 0
    avg_credit = df["AMT_CREDIT"].median() if "AMT_CREDIT" in df.columns else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Applicants", f"{total:,}")
    k2.metric("Default Rate", f"{default_rate:.1f}%", delta="High Risk")
    k3.metric("Median Income", f"₹{avg_income:,.0f}")
    k4.metric("Median Loan", f"₹{avg_credit:,.0f}")

    st.divider()

    col_left, col_right = st.columns(2)

    # ── Target distribution ───────────────────────────────────────────────────
    with col_left:
        st.subheader("1. Loan Default Distribution")
        if "TARGET" in df.columns:
            counts = df["TARGET"].value_counts().reset_index()
            counts.columns = ["Status", "Count"]
            counts["Label"] = counts["Status"].map({0: "Repaid", 1: "Defaulted"})
            fig = px.pie(
                counts, values="Count", names="Label",
                color="Label",
                color_discrete_map={"Repaid": "#27ae60", "Defaulted": "#e74c3c"},
                hole=0.4,
                title="Class Balance"
            )
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight 1:** Severe class imbalance (~8% defaults) — "
                    "model uses `scale_pos_weight` to handle this.")

    # ── External scores ───────────────────────────────────────────────────────
    with col_right:
        st.subheader("2. External Credit Scores vs Default")
        ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
        if ext_cols and "TARGET" in df.columns:
            score_col = st.selectbox("Select score", ext_cols, key="ext_score_sel")
            fig = px.histogram(
                df.dropna(subset=[score_col]),
                x=score_col, color="TARGET",
                color_discrete_map={0: "#27ae60", 1: "#e74c3c"},
                barmode="overlay", opacity=0.65,
                nbins=50,
                labels={"TARGET": "Default", score_col: "Score (0–1)"},
                title=f"{score_col} by Default Status",
            )
            fig.update_layout(legend_title="0=Repaid  1=Defaulted")
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight 2:** Defaulters consistently have lower external "
                    "credit scores — the top predictive signal in the model.")

    st.divider()
    col_l2, col_r2 = st.columns(2)

    # ── Default rate by category ──────────────────────────────────────────────
    with col_l2:
        st.subheader("3. Default Rate by Category")
        cat_options = {
            "Education": "NAME_EDUCATION_TYPE",
            "Income Type": "NAME_INCOME_TYPE",
            "Gender": "CODE_GENDER",
            "Contract Type": "NAME_CONTRACT_TYPE",
            "Car Owner": "FLAG_OWN_CAR",
        }
        available = {k: v for k, v in cat_options.items() if v in df.columns}
        sel_cat = st.selectbox("Group by", list(available.keys()), key="cat_sel")
        if "TARGET" in df.columns and sel_cat:
            col_name = available[sel_cat]
            dr = (
                df.groupby(col_name)["TARGET"]
                .mean()
                .reset_index()
                .rename(columns={"TARGET": "Default Rate %"})
                .sort_values("Default Rate %", ascending=False)
            )
            dr["Default Rate %"] = (dr["Default Rate %"] * 100).round(2)
            fig = px.bar(
                dr, x="Default Rate %", y=col_name,
                orientation="h",
                color="Default Rate %",
                color_continuous_scale="RdYlGn_r",
                title=f"Default Rate by {sel_cat}",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight 3:** Education level strongly correlates with "
                    "default risk — lower education = higher default rates.")

    # ── Age analysis ──────────────────────────────────────────────────────────
    with col_r2:
        st.subheader("4. Age vs Default Rate")
        if "DAYS_BIRTH" in df.columns and "TARGET" in df.columns:
            df_age = df.copy()
            df_age["AGE"] = (-df_age["DAYS_BIRTH"] / 365.25).round(0)
            df_age["AGE_BIN"] = pd.cut(df_age["AGE"], bins=[18, 25, 35, 45, 55, 65, 100],
                                        labels=["18-25","25-35","35-45","45-55","55-65","65+"])
            age_dr = (
                df_age.groupby("AGE_BIN", observed=True)["TARGET"]
                .mean()
                .reset_index()
                .rename(columns={"TARGET": "Default Rate %"})
            )
            age_dr["Default Rate %"] = (age_dr["Default Rate %"] * 100).round(2)
            fig = px.bar(
                age_dr, x="AGE_BIN", y="Default Rate %",
                color="Default Rate %",
                color_continuous_scale="RdYlGn_r",
                title="Default Rate by Age Group",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight 4:** Younger applicants (18–35) have significantly "
                    "higher default rates, likely due to less stable employment.")

    st.divider()
    col_l3, col_r3 = st.columns(2)

    # ── Income vs credit scatter ──────────────────────────────────────────────
    with col_l3:
        st.subheader("5. Income vs Loan Amount")
        if all(c in df.columns for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "TARGET"]):
            sample = df.sample(min(2000, len(df)), random_state=42)
            fig = px.scatter(
                sample,
                x="AMT_INCOME_TOTAL", y="AMT_CREDIT",
                color="TARGET",
                color_discrete_map={0: "#27ae60", 1: "#e74c3c"},
                opacity=0.5,
                labels={"AMT_INCOME_TOTAL": "Income (₹)", "AMT_CREDIT": "Loan Amount (₹)", "TARGET": "Default"},
                title="Income vs Loan Amount (sample 2,000)",
                range_x=[0, df["AMT_INCOME_TOTAL"].quantile(0.98)],
                range_y=[0, df["AMT_CREDIT"].quantile(0.98)],
            )
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight 5:** High credit-to-income ratio (points in top-left) "
                    "strongly associates with defaults.")

    # ── Missing values ────────────────────────────────────────────────────────
    with col_r3:
        st.subheader("6. Missing Value Analysis")
        from src.utils.helpers import missing_summary
        miss = missing_summary(df)
        if len(miss) > 0:
            top_miss = miss.head(15).reset_index()
            top_miss.columns = ["Column", "Missing Count", "Missing %"]
            fig = px.bar(
                top_miss, x="Missing %", y="Column",
                orientation="h",
                color="Missing %",
                color_continuous_scale="Oranges",
                title="Top 15 Columns by Missing %",
            )
            fig.add_vline(x=60, line_dash="dash", line_color="red",
                          annotation_text="60% drop threshold")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values detected!")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 : RISK PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🤖 Credit Risk Prediction")
    st.caption("Enter applicant details to get an AI-powered risk score with SHAP explainability.")

    predictor = get_predictor()
    model_ready = predictor.is_ready()

    if not model_ready:
        st.warning(
            "⚠️ Trained model not found. "
            "Run `python -m src.ml.train --sample 0.2` to train quickly, "
            "or `python -m src.ml.train` for full training."
        )
        st.info("While the model trains, you can explore EDA and Talk-to-Data tabs.")

    st.subheader("Applicant Information")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**👤 Demographics**")
            gender = st.selectbox("Gender", ["M", "F"])
            age = st.slider("Age (years)", 18, 70, 35)
            children = st.number_input("Number of children", 0, 10, 0)
            education = st.selectbox("Education", [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
            ])
            family_status = st.selectbox("Family Status", [
                "Single / not married", "Married", "Civil marriage",
                "Widow", "Separated",
            ])

        with c2:
            st.markdown("**💼 Employment & Income**")
            income_type = st.selectbox("Income Type", [
                "Working", "Commercial associate",
                "Pensioner", "State servant",
            ])
            income = st.number_input("Annual Income (₹)", 10000, 10000000, 150000, step=5000)
            employed_years = st.slider("Years employed", 0, 40, 5)
            occupation = st.selectbox("Occupation", [
                "Laborers", "Core staff", "Managers", "Drivers",
                "Sales staff", "Security staff", "Accountants",
                "Medicine staff", "Cleaning staff", "Other",
            ])
            own_car = st.radio("Owns a car?", ["Y", "N"], horizontal=True)
            own_realty = st.radio("Owns realty?", ["Y", "N"], horizontal=True)

        with c3:
            st.markdown("**💳 Loan Details**")
            contract_type = st.selectbox("Contract Type", ["Cash loans", "Revolving loans"])
            credit_amount = st.number_input("Loan Amount (₹)", 10000, 5000000, 500000, step=10000)
            annuity = st.number_input("Annual Annuity (₹)", 5000, 500000, 50000, step=1000)
            goods_price = st.number_input("Goods Price (₹)", 0, 5000000, 450000, step=10000)
            ext1 = st.slider("External Score 1 (0–1)", 0.0, 1.0, 0.5, 0.01)
            ext2 = st.slider("External Score 2 (0–1)", 0.0, 1.0, 0.55, 0.01)
            ext3 = st.slider("External Score 3 (0–1)", 0.0, 1.0, 0.5, 0.01)

        submitted = st.form_submit_button("🔍 Assess Credit Risk", type="primary", use_container_width=True)

    if submitted:
        applicant = {
            "CODE_GENDER": gender,
            "DAYS_BIRTH": int(-age * 365.25),
            "CNT_CHILDREN": children,
            "NAME_EDUCATION_TYPE": education,
            "NAME_FAMILY_STATUS": family_status,
            "NAME_INCOME_TYPE": income_type,
            "AMT_INCOME_TOTAL": float(income),
            "DAYS_EMPLOYED": int(-employed_years * 365.25) if employed_years > 0 else 365243,
            "OCCUPATION_TYPE": occupation,
            "FLAG_OWN_CAR": own_car,
            "FLAG_OWN_REALTY": own_realty,
            "NAME_CONTRACT_TYPE": contract_type,
            "AMT_CREDIT": float(credit_amount),
            "AMT_ANNUITY": float(annuity),
            "AMT_GOODS_PRICE": float(goods_price),
            "EXT_SOURCE_1": ext1,
            "EXT_SOURCE_2": ext2,
            "EXT_SOURCE_3": ext3,
            "CNT_FAM_MEMBERS": float(children + 1),
            "REGION_POPULATION_RELATIVE": 0.02,
        }

        if model_ready:
            with st.spinner("Calculating risk score …"):
                result = predictor.predict_single(applicant)

            band = result["risk_band"]
            prob = result["probability"]
            score = result["risk_score"]
            color = risk_band_color(band)

            # ── Risk summary ─────────────────────────────────────────────────
            st.divider()
            st.subheader("📊 Risk Assessment Result")

            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Default Probability", f"{prob:.1%}")
            rc2.metric("Risk Score (0–100)", f"{score}")
            with rc3:
                st.markdown(
                    f'<div style="text-align:center; padding:10px;">'
                    f'<span class="risk-badge" style="background:{color}; '
                    f'font-size:1.3rem; padding:10px 30px;">{band} Risk</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # ── Risk gauge ───────────────────────────────────────────────────
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Score", "font": {"size": 20}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 30], "color": "#d5f4e6"},
                        {"range": [30, 60], "color": "#fef9e7"},
                        {"range": [60, 100], "color": "#fadbd8"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value": score,
                    },
                },
            ))
            fig_gauge.update_layout(height=280)
            st.plotly_chart(fig_gauge, use_container_width=True)

            # ── SHAP explanation ─────────────────────────────────────────────
            st.subheader("🔍 SHAP Explainability")
            evaluator = get_evaluator()
            with st.spinner("Computing SHAP values …"):
                try:
                    shap_result = evaluator.explain_single(applicant, top_n=10)
                    top_feats = shap_result["top_features"]

                    # Bar chart
                    shap_df = pd.DataFrame(top_feats)
                    colors_shap = ["#e74c3c" if v > 0 else "#27ae60" for v in shap_df["shap_value"]]
                    fig_shap = px.bar(
                        shap_df,
                        x="shap_value", y="feature",
                        orientation="h",
                        color="direction",
                        color_discrete_map={
                            "increases risk": "#e74c3c",
                            "decreases risk": "#27ae60",
                        },
                        title="Top Feature Contributions (SHAP)",
                        labels={"shap_value": "SHAP Value (log-odds)", "feature": "Feature"},
                    )
                    fig_shap.update_layout(height=400)
                    st.plotly_chart(fig_shap, use_container_width=True)

                    # NL explanation of SHAP
                    nl_sql_e = get_nl_sql()
                    with st.spinner("Generating explanation …"):
                        explanation = nl_sql_e.explain_shap(band, prob, top_feats)
                    st.info(f"🤖 **Explanation:** {explanation}")

                except Exception as e:
                    st.warning(f"SHAP not available (model not trained yet): {e}")
                    st.info("Train the model first: `python -m src.ml.train --sample 0.2`")

        else:
            # Demo mode
            import random
            demo_prob = random.uniform(0.05, 0.85)
            demo_band = probability_to_risk_band(demo_prob)
            st.warning("⚠️ Model not trained – showing demo output")
            st.metric("Demo Default Probability", f"{demo_prob:.1%}")
            st.metric("Demo Risk Band", demo_band)
            st.info("Train the model to get real predictions.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 : DECISION RULES
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("📋 AI-Derived Credit Decision Rules")
    st.caption("Business-readable rules extracted from the XGBoost model's feature importance (gain).")

    predictor_r = get_predictor()
    if predictor_r.is_ready():
        evaluator_r = get_evaluator()
        with st.spinner("Deriving rules …"):
            rules = evaluator_r.derive_rules()

        if rules:
            st.success(f"✅ {len(rules)} rules derived from ML model")

            for i, rule in enumerate(rules, 1):
                with st.expander(f"Rule {i}: {rule['description']}", expanded=(i <= 3)):
                    rc1, rc2 = st.columns([3, 1])
                    with rc1:
                        st.code(f"IF {rule['rule']}  →  {rule['action']}", language="sql")
                        st.caption(f"Feature: `{rule['feature']}` | Importance (gain): {rule['importance_gain']:,.0f}")
                    with rc2:
                        st.markdown("**Action**")
                        st.error(rule["action"])

            st.divider()
            st.subheader("📊 Feature Importance (Model Gain)")
            from src.ml.train import get_feature_importance
            fi_df = get_feature_importance(top_n=20)
            fig_fi = px.bar(
                fi_df,
                x="importance", y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Blues",
                title="Top 20 Features by XGBoost Gain Importance",
            )
            fig_fi.update_layout(height=500)
            st.plotly_chart(fig_fi, use_container_width=True)

        else:
            st.info("No rules derived — ensure model is trained.")
    else:
        st.warning("⚠️ Model not trained yet.")
        st.markdown("""
        ### Sample Decision Rules (Pre-defined)
        These are illustrative rules based on domain knowledge:

        | # | Rule | Action |
        |---|------|--------|
        | 1 | EXT_SOURCE_3 < 0.35 | Flag HIGH risk |
        | 2 | CREDIT_INCOME_RATIO > 5 | Flag HIGH risk |
        | 3 | DAYS_EMPLOYED = 365243 (unemployed) | Flag MEDIUM risk |
        | 4 | bureau_total_credit_overdue > 0 | Flag HIGH risk |
        | 5 | prev_refused_count ≥ 2 | Flag HIGH risk |
        """)
        st.info("Train the model to derive ML-backed rules: `python -m src.ml.train --sample 0.2`")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 : TALK TO DATA
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("💬 Talk to Data")
    st.caption("Ask questions in plain English — Ollama or the rule-based engine converts them to SQL.")

    nl_sql = get_nl_sql()
    st.info(f"🤖 Backend: **{nl_sql.backend_name}**  — no paid API needed")

    # Query runner (uses a hash of df shape as cache key)
    df_hash = f"{df.shape[0]}_{df.shape[1]}"
    qr = get_query_runner(df_hash, df)

    # ── Suggested queries ─────────────────────────────────────────────────────
    st.subheader("💡 Try these questions:")
    suggestions = [
        "What is the default rate by gender?",
        "Show top 5 occupations with highest default rate",
        "What is the average income for defaulters vs non-defaulters?",
        "How many applicants have more than 2 children?",
        "What is the default rate by education level?",
        "Show average loan amount for each contract type",
        "How many applicants own a car and defaulted?",
    ]
    cols = st.columns(3)
    selected_suggestion = None
    for i, sug in enumerate(suggestions[:6]):
        if cols[i % 3].button(sug, key=f"sug_{i}", use_container_width=True):
            selected_suggestion = sug

    st.divider()

    # ── Chat history ──────────────────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Question input
    question = st.text_input(
        "Your question:",
        value=selected_suggestion or "",
        placeholder="e.g. What is the average income for people who defaulted?",
        key="nl_question",
    )

    col_ask, col_clear = st.columns([4, 1])
    ask_btn = col_ask.button("🔍 Ask", type="primary", use_container_width=True)
    if col_clear.button("🗑️ Clear history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    if ask_btn and question.strip():
        with st.spinner("🤔 Translating to SQL …"):
            nl_result = nl_sql.convert(question)

        if not nl_result["valid"] or not nl_result["sql"]:
            st.error(f"❌ Could not generate SQL: {nl_result['error']}")
        else:
            sql = nl_result["sql"]
            explanation_sql = nl_result["explanation"]

            if show_raw_sql:
                with st.expander("📄 Generated SQL", expanded=True):
                    st.code(sql, language="sql")
                    st.caption(f"*{explanation_sql}*")

            with st.spinner("⚙️ Running query …"):
                qr_result = qr.run(sql)

            if qr_result["error"]:
                st.error(f"❌ SQL execution error: {qr_result['error']}")
            else:
                result_df = pd.DataFrame(qr_result["data"])
                st.success(f"✅ Query returned {qr_result['row_count']} rows")

                # Show table
                st.dataframe(result_df, use_container_width=True)

                # LLM business insight
                with st.spinner("💡 Generating insight …"):
                    insight = nl_sql.explain_result(
                        question, sql,
                        result_df.head(20).to_json(orient="records")
                    )
                st.info(f"🤖 **Business Insight:** {insight}")

                # Auto-chart if 2 columns
                if len(result_df.columns) == 2:
                    col_a, col_b = result_df.columns
                    if result_df[col_b].dtype in [np.float64, np.int64, float, int]:
                        fig = px.bar(result_df, x=col_a, y=col_b, title=question)
                        st.plotly_chart(fig, use_container_width=True)

                # Save to history
                st.session_state.chat_history.append({
                    "question": question,
                    "sql": sql,
                    "rows": qr_result["row_count"],
                    "insight": insight,
                })

    # ── History ───────────────────────────────────────────────────────────────
    if st.session_state.chat_history:
        st.divider()
        st.subheader("📜 Query History")
        for i, item in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
            with st.expander(f"Q{i}: {item['question'][:80]}…", expanded=False):
                st.code(item["sql"], language="sql")
                st.caption(f"Returned {item['rows']} rows")
                st.info(item["insight"])