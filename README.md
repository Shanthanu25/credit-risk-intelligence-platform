# 🏦 Credit Risk Intelligence Platform

> AI-powered loan default prediction, explainability, and analytics — built for the NeoStats AI Engineer assignment.

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit UI (src/app.py)                   │
│   ┌──────────┐  ┌──────────────┐  ┌──────────┐  ┌──────────┐  │
│   │   EDA    │  │ Risk Predict │  │  Rules   │  │  Chat    │  │
│   │  Tab 1   │  │    Tab 2     │  │  Tab 3   │  │  Tab 4   │  │
│   └────┬─────┘  └──────┬───────┘  └────┬─────┘  └────┬─────┘  │
└────────┼───────────────┼───────────────┼──────────────┼────────┘
         │               │               │              │
    ┌────▼────┐    ┌──────▼──────┐  ┌────▼────┐  ┌─────▼──────┐
    │  Data   │    │  ML Layer   │  │ Evaluate│  │Talk-to-Data│
    │ Loader  │    │  Predictor  │  │  SHAP   │  │  NL→SQL    │
    │Preproc  │    │  XGBoost    │  │  Rules  │  │  Ollama / rule-based    │
    └────┬────┘    └──────┬──────┘  └─────────┘  └─────┬──────┘
         │                │                             │
    ┌────▼────────────────▼─────────────────────────────▼───────┐
    │         Home Credit CSV Data  ←→  SQLite (in-memory)       │
    └────────────────────────────────────────────────────────────┘
                              Docker Container
```

### Components

| Module | Path | Responsibility |
|--------|------|----------------|
| Data Loader | `src/data/loader.py` | Load & join CSV tables |
| Preprocessor | `src/data/preprocessor.py` | Feature engineering, imputation, encoding |
| Model Trainer | `src/ml/train.py` | XGBoost training pipeline |
| Predictor | `src/ml/predict.py` | Inference & risk scoring |
| Evaluator | `src/ml/evaluate.py` | SHAP explainability & decision rules |
| NL→SQL | `src/talk_to_data/nl_to_sql.py` | Ollama / rule-based NL to SQL |
| Query Runner | `src/talk_to_data/query_runner.py` | Execute SQL on in-memory SQLite |
| Prompt Templates | `src/talk_to_data/prompt_templates.py` | Versioned LLM prompts |
| UI | `src/app.py` | Streamlit 4-tab application |

---

## 🚀 Quick Start (Docker)

### Prerequisites
- Docker & Docker Compose installed
- Home Credit dataset CSVs (from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data))
- Ollama installed locally (optional; rule-based fallback works offline)

### Steps

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd credit_risk_platform

# 2. Configure environment
# Edit `.env` and set:
#   LLM_BACKEND=ollama
#   OLLAMA_HOST=http://localhost:11434
#   OLLAMA_MODEL=llama3.2

# 3. Place dataset files
mkdir -p data
# Copy application_train.csv (required)
# Optionally: bureau.csv, previous_application.csv

# 4. Launch
docker-compose up --build

# 5. Open browser
# http://localhost:8501
```

### Train the model (inside container)

```bash
# Quick training on 20% data (~2 min)
docker-compose exec credit-risk-app python -m src.ml.train --sample 0.2

# Full training (~15-30 min depending on hardware)
docker-compose exec credit-risk-app python -m src.ml.train
```

---

## 💻 Local Development (without Docker)

```bash
# Install Python 3.11+, then:
pip install -r requirements.txt

# Set environment variables
export LLM_BACKEND=ollama
export OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=llama3.2
export DATA_DIR=./data
export MODEL_PATH=./models/credit_risk_model.joblib
export PREPROCESSOR_PATH=./models/preprocessor.joblib

# Run EDA
python notebooks/eda.py

# Train model
python -m src.ml.train --sample 0.2

# Launch app
streamlit run src/app.py
```

---

## 🤖 Model Design

### Algorithm Choice: XGBoost
XGBoost was chosen over alternatives because:
- Best-in-class for tabular credit risk data (Kaggle benchmarks)
- Native `scale_pos_weight` for class imbalance
- SHAP TreeExplainer support for fast, exact explanations
- `early_stopping_rounds` prevents overfitting without manual tuning

### Class Imbalance Strategy
The dataset is ~92% non-default / ~8% default.

| Strategy | How |
|----------|-----|
| `scale_pos_weight` | Set to `neg_count / pos_count` (~11.5x) — XGBoost's built-in reweighting |
| Stratified split | `StratifiedKFold` ensures equal class distribution in train/test |
| PR-AUC monitoring | More informative than ROC-AUC for imbalanced datasets |

### Feature Engineering
Key engineered ratios:
- `CREDIT_INCOME_RATIO` = AMT_CREDIT / AMT_INCOME_TOTAL
- `ANNUITY_INCOME_RATIO` = AMT_ANNUITY / AMT_INCOME_TOTAL
- `DAYS_EMPLOYED_ANOMALY` = 1 if DAYS_EMPLOYED == 365243 (unemployed sentinel)

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **ROC-AUC** | Area under ROC curve — overall discrimination ability |
| **PR-AUC** | Area under Precision-Recall curve — critical for imbalanced data |
| Best iteration | Logged via XGBoost's early stopping |

Expected results (full dataset): ROC-AUC ≈ 0.76–0.78, PR-AUC ≈ 0.30–0.35

---

## 💬 Talk-to-Data (NL→SQL)

### How It Works
1. User types a question in plain English
2. Ollama (llama3.2 / mistral) converts it to SQLite SQL using a structured system prompt
3. SQL is validated against allowed column names (hallucination guard)
4. Query runs on in-memory SQLite loaded from application_train.csv
5. Results displayed as table + auto-chart
6. Ollama generates a 2–3 sentence business insight from the results

### Prompt Engineering Approach
- **System prompt** is versioned in `prompt_templates.py` — separated from code
- **Few-shot examples** (5 queries) guide the model toward correct schema usage
- **Strict output format**: JSON `{"sql": "...", "explanation": "..."}` only
- **Hallucination guard**: generated column names validated against allowed set
- **Retry logic**: if first response isn't valid JSON, retry with stricter instruction
- **Token efficiency**: schema provided once in system prompt, not repeated per turn
- **Fallback**: if Ollama is not available, the rule-based parser still returns a safe query

### Sample Working Queries
1. "What is the default rate by gender?"
2. "Show top 5 occupations with highest default rate"
3. "What is the average income for defaulters vs non-defaulters?"
4. "How many applicants have more than 2 children?"
5. "What is the default rate by education level?"
6. "Show average loan amount for each contract type"
7. "How many applicants own a car and defaulted?"

---

## 🔍 Explainable AI (SHAP)

Uses `shap.TreeExplainer` for fast, exact SHAP values on XGBoost:
- **Single applicant**: shows top 10 feature contributions as a waterfall/bar chart
- **Direction**: whether each feature _increases_ or _decreases_ default risk
- **LLM narration**: Ollama translates SHAP values into a plain-English credit officer explanation

### Decision Rules
Rules are derived from XGBoost's feature importance (gain) and mapped to domain-meaningful thresholds:
- High gain importance → the feature was used heavily in splits → generates a threshold rule
- Rules are presented as `IF <condition> → THEN <action>` for audit/regulatory use

---

## 📁 Project Structure

```
credit_risk_platform/
├── data/                         # Home Credit CSVs (not committed)
├── documents/
│   └── project_presentation.pdf # Project presentation
├── notebooks/
│   ├── eda.ipynb                 # Exploratory Data Analysis
│   └── eda.py                   # Converted ipynb to .py
├── src/
│   ├── data/
│   │   ├── loader.py             # Load and join dataset tables
│   │   └── preprocessor.py      # Cleaning, encoding, imputation
│   ├── ml/
│   │   ├── train.py              # Model training pipeline
│   │   ├── predict.py            # Inference and scoring
│   │   └── evaluate.py          # Metrics ROC-AUC, PR-AUC, SHAP, rules
│   ├── talk_to_data/
│   │   ├── nl_to_sql.py          # NL → SQL using Ollama or rule-based engine
│   │   ├── query_runner.py       # Execute and return SQL results
│   │   └── prompt_templates.py  # Versioned prompt templates
│   ├── utils/
│   │   ├── logger.py             # Logging setup
│   │   ├── config.py             # Configuration settings
│   │   ├── helpers.py            # Utility/helper functions
│   │   └── docker_utils.py      # Docker & data path utilities
│   └── app.py                   # Main Streamlit UI
├── sql/
│   └── schema.sql               # Structured SQL DB schema (reference)
├── models/                      # Saved model artifacts (.pkl / .joblib)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```


# 📸 Application Screenshots

## 🏠 Home Dashboard

![Home](screenshots/Home.png)

---

## 📊 Exploratory Data Analysis (EDA)

### EDA Overview

![EDA1](screenshots/EDA1.jpeg)

### Missing Values & Feature Analysis

![EDA2](screenshots/EDA2.jpeg)

### Business Insights & Visualizations

![EDA3](screenshots/EDA3.jpeg)

---

## 🎯 Credit Risk Prediction

![Risk Prediction](screenshots/Risk_Prediction.jpeg)

---

## 🔍 Risk Assessment & SHAP Explainability

![Risk Assessment and SHAP](screenshots/risk_assessment_AND_SHAP.jpeg)

---

## 📜 Business Decision Rules

### Decision Rules View 1

![Decision Rules](screenshots/decision_rules.jpeg)

### Decision Rules View 2

![Decision Rules 2](screenshots/decision_rules2.jpeg)

---

## 💬 Talk-to-Data (NL → SQL)

### Query Example 1

![Talk to Data 1](screenshots/talk_to_data.jpeg)

### Query Example 2

![Talk to Data 2](screenshots/talk_to_data2.jpeg)

### Query Example 3

![Talk to Data 3](screenshots/talk_to_data3.jpeg)

---

## 🐳 Dockerized Deployment

![Docker](screenshots/Docker.png)

The application is fully containerized using Docker and Docker Compose. The evaluator can launch the entire platform using:

```bash
docker compose up --build
```

and access the application at:

```text
http://localhost:8501
```



---

## ⚠️ Known Limitations & Improvements

| Limitation | Possible Improvement |
|------------|----------------------|
| SQLite in-memory reloads on restart | Use PostgreSQL + persistent volume |
| No authentication | Add Streamlit auth or OAuth |
| Single-node training | Distribute with Dask or Spark |
| Model retraining requires manual command | Add scheduled retraining pipeline |
| SHAP global plots use small sample | Use background dataset for more accurate global SHAP |
| Talk-to-Data only covers main table | Extend QueryRunner to support JOINs across tables |
| No A/B model comparison | Add champion-challenger model framework |

---

## 📊 Dataset

**Home Credit Default Risk** — [Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Required files (place in `data/`):
- `application_train.csv` (**required** — 307,511 rows)
- `bureau.csv` (optional — adds credit history features)
- `previous_application.csv` (optional — adds prior application features)

---

## 📄 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `LLM_BACKEND` | Default: `ollama` | Use `ollama` for local model or `rule_based` for offline fallback |
| `OLLAMA_HOST` | Default: `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | Default: `llama3.2` | Preferred Ollama model name |
| `DATA_DIR` | Default: `/app/data` | Path to CSV dataset files |
| `MODEL_PATH` | Default: `/app/models/credit_risk_model.joblib` | Trained model path |
| `PREPROCESSOR_PATH` | Default: `/app/models/preprocessor.joblib` | Preprocessor path |
| `LOG_LEVEL` | Default: `INFO` | Logging verbosity |