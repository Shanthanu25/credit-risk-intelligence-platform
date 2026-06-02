-- ============================================================
-- Credit Risk Platform – SQLite Schema (Reference / Optional)
-- ============================================================
-- This file documents the schema of the in-memory SQLite database
-- used by the Talk-to-Data module.
-- The table is created dynamically from application_train.csv via
-- pandas .to_sql(), so this file is for documentation only.
-- ============================================================

CREATE TABLE IF NOT EXISTS applications (
    -- ── Identifiers ──────────────────────────────────────────
    SK_ID_CURR                    INTEGER PRIMARY KEY,

    -- ── Target ───────────────────────────────────────────────
    TARGET                        INTEGER,          -- 1 = defaulted, 0 = repaid

    -- ── Contract & Loan ──────────────────────────────────────
    NAME_CONTRACT_TYPE            TEXT,             -- 'Cash loans' | 'Revolving loans'
    AMT_CREDIT                    REAL,             -- Loan amount
    AMT_ANNUITY                   REAL,             -- Yearly annuity
    AMT_INCOME_TOTAL              REAL,             -- Annual income
    AMT_GOODS_PRICE               REAL,             -- Goods price

    -- ── Demographics ─────────────────────────────────────────
    CODE_GENDER                   TEXT,             -- 'M' | 'F'
    FLAG_OWN_CAR                  TEXT,             -- 'Y' | 'N'
    FLAG_OWN_REALTY               TEXT,             -- 'Y' | 'N'
    CNT_CHILDREN                  INTEGER,
    CNT_FAM_MEMBERS               REAL,
    DAYS_BIRTH                    INTEGER,          -- Negative (days from application)
    DAYS_EMPLOYED                 INTEGER,          -- Negative = employed; 365243 = unemployed

    -- ── Socioeconomic ────────────────────────────────────────
    NAME_INCOME_TYPE              TEXT,
    NAME_EDUCATION_TYPE           TEXT,
    NAME_FAMILY_STATUS            TEXT,
    NAME_HOUSING_TYPE             TEXT,
    OCCUPATION_TYPE               TEXT,
    REGION_POPULATION_RELATIVE    REAL,

    -- ── External Credit Scores ───────────────────────────────
    EXT_SOURCE_1                  REAL,
    EXT_SOURCE_2                  REAL,
    EXT_SOURCE_3                  REAL,

    -- ── Engineered (added by preprocessor) ───────────────────
    CREDIT_INCOME_RATIO           REAL,
    ANNUITY_INCOME_RATIO          REAL,
    DAYS_EMPLOYED_ANOMALY         INTEGER,

    -- ── Bureau aggregates (joined from bureau.csv) ───────────
    bureau_loan_count             INTEGER,
    bureau_active_loans           INTEGER,
    bureau_avg_days_credit        REAL,
    bureau_total_credit_sum       REAL,
    bureau_total_credit_overdue   REAL,

    -- ── Previous application aggregates ──────────────────────
    prev_app_count                INTEGER,
    prev_approved_count           INTEGER,
    prev_refused_count            INTEGER,
    prev_avg_credit               REAL,
    prev_avg_annuity              REAL
);

-- Useful indices for common query patterns
CREATE INDEX IF NOT EXISTS idx_target         ON applications(TARGET);
CREATE INDEX IF NOT EXISTS idx_gender         ON applications(CODE_GENDER);
CREATE INDEX IF NOT EXISTS idx_education      ON applications(NAME_EDUCATION_TYPE);
CREATE INDEX IF NOT EXISTS idx_income_type    ON applications(NAME_INCOME_TYPE);
CREATE INDEX IF NOT EXISTS idx_occupation     ON applications(OCCUPATION_TYPE);