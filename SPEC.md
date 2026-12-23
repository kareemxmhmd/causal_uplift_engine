# SPEC.md — A/B Experimentation & Causal Uplift Engine

## 1. Project Overview & Goal
Build an end-to-end statistical experimentation and causal uplift modeling system on the **Kevin Hillstrom MineThatData E-Mail Analytics dataset** (64,000 randomized customers).

Unlike standard response/propensity models that predict $P(Y=1 \mid X)$, this system estimates the **Conditional Average Treatment Effect (CATE)**:
$$\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$$
to separate **Persuadables** (customers who buy only if targeted) from **Sure Things**, **Lost Causes**, and **Sleeping Dogs** (negative uplift), maximizing net incremental marketing profit.

---

## 2. Environment & Engineering Constraints
- **OS & Hardware:** Linux (CPU-only execution; no CUDA dependencies).
- **Language & Package Manager:** Python 3.11.
- **Database Layer:** PostgreSQL 16 (via Docker) for primary storage, cohort analytics, and feature engineering; DuckDB fallback for fast, zero-dependency CI/unit testing of SQL scripts.
- **ML & Stats Stack:** `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `lightgbm`, `xgboost`, `sqlalchemy`, `psycopg[binary]`, `duckdb`.
- **Serving & Quality:** `fastapi`, `uvicorn`, `pydantic>=2.0`, `pytest`, `ruff`, `docker`, `docker-compose`, GitHub Actions CI.

---

## 3. Data Contract & SQL Pipeline (`sql/`)

### 3.1 Source Dataset (`raw_hillstrom`)
- **Rows:** 64,000 customers randomly split across 3 arms:
  - `No E-Mail` (Control, $T=0$)
  - `Mens E-Mail` (Treatment 1, $T=1$)
  - `Womens E-Mail` (Treatment 2, $T=2$)
- **Pre-treatment Covariates ($X$):** `recency` (1–12 months), `history_segment`, `history` (past 12m spend in USD), `mens` (0/1), `womens` (0/1), `zip_code` (`Urban`, `Suburban`, `Rural`), `newbie` (0/1), `channel` (`Web`, `Phone`, `Multichannel`).
- **Post-treatment Outcomes ($Y$, 2-week window):** `visit` (0/1), `conversion` (0/1), `spend` (USD $\ge 0$).

### 3.2 SQL Layers
1. `sql/01_schema_and_load.sql`: Creates `raw_hillstrom` with strict `CHECK` constraints and loads CSV data.
2. `sql/02_ab_experiment_metrics.sql`: Creates view `ab_experiment_metrics` computing per-arm sample size, `visit_rate`, `conversion_rate`, `visit_to_conv_rate`, `avg_spend_per_user` (ARPU), `avg_order_value` (AOV), `spend_std`, and absolute/relative lift vs. `No E-Mail`.
3. `sql/03_ml_features.sql`: Creates `ml_features` isolating pre-treatment features (`recency`, `log_history`, `raw_history`, `spend_velocity`, `bought_mens_past`, `bought_womens_past`, `bought_both_categories`, `is_newbie`, one-hot `channel_*`, one-hot `zip_*`, `history_tier`) from `treatment_arm` and post-treatment targets (`target_visit`, `target_conversion`, `target_spend`).

### 3.3 Anti-Leakage & Anti-Skew Rules
- Post-treatment columns (`visit`, `conversion`, `spend`) MUST NEVER enter feature matrices $X$ or preprocessing scalers/encoders.
- `src/uplift_engine/features/transforms.py` MUST mirror `sql/03_ml_features.sql` deterministically for single-record API inference.

---

## 4. Statistical Experimentation Module (`src/uplift_engine/experiment/`)

Must produce a structured report (`artifacts/ab_experiment_report.json`) covering:
1. **Sample Ratio Mismatch (SRM) Check (`srm.py`):**
   - Run Pearson's $\chi^2$ goodness-of-fit test comparing observed arm counts against expected equal allocation ($1/3$ each). Fail/flag experiment if $p < 0.01$.
2. **Covariate Balance Check (`srm.py`):**
   - Compute Standardized Mean Difference (SMD) across arms for `recency`, `history`, `newbie`, `mens`, `womens`. Assert $|\text{SMD}| < 0.10$.
3. **CUPED Variance Reduction (`cuped.py`):**
   - Use pre-experiment covariate $X_{\text{pre}} = \ln(1 + \text{history})$ to compute adjusted outcome:
     $$Y_{\text{cuped}} = Y - \theta \left(X_{\text{pre}} - \bar{X}_{\text{pre}}\right), \quad \theta = \frac{\text{Cov}(Y, X_{\text{pre}})}{\text{Var}(X_{\text{pre}})}$$
   - Report percentage variance reduction achieved on `visit` and `spend`.
4. **Hypothesis Testing & Confidence Intervals (`inference.py`):**
   - Compute Average Treatment Effect (ATE), relative lift %, Welch's two-sample t-test p-values, and 95% confidence intervals for both raw and CUPED-adjusted outcomes (`Mens E-Mail vs Control`, `Womens E-Mail vs Control`, and `Any E-Mail vs Control`).

---

## 5. Causal Uplift Modeling & Evaluation (`models/`, `evaluation/`)

### 5.1 Experimental Framing & Data Split
- Primary modeling formulation: Binary treatment (`Any E-Mail` $T \in \{0,1\}$, or configurable arm `Mens E-Mail` vs `No E-Mail` in `configs/config.yaml`) predicting incremental `visit` ($\hat{\tau}_{\text{visit}}$) and incremental `spend` ($\hat{\tau}_{\text{spend}}$).
- Stratified 70/15/15 split (`train` / `val` / `test`) stratified on `(treatment_arm, target_conversion)` with fixed random seed (`42`).

### 5.2 Models to Implement
1. **Baseline Propensity/Response Model (`baseline.py`):** Trains a single `LGBMClassifier` on $P(Y=1 \mid X)$ ignoring treatment $T$, ranking users by raw conversion probability.
2. **T-Learner (`t_learner.py`):** Fits two separate models $\hat{\mu}_0(x) = \mathbb{E}[Y \mid X=x, T=0]$ and $\hat{\mu}_1(x) = \mathbb{E}[Y \mid X=x, T=1]$ using `LightGBM` (and optional `XGBoost`), predicting $\hat{\tau}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$.
3. **X-Learner (`x_learner.py`):** Two-stage meta-learner estimating imputed treatment effects $\tilde{D}_i^1 = Y_i^1 - \hat{\mu}_0(X_i^1)$ and $\tilde{D}_i^0 = \hat{\mu}_1(X_i^0) - Y_i^0$, fitting second-stage models $\hat{\tau}_1(x), \hat{\tau}_0(x)$, and weighting via propensity score $\hat{e}(x) = P(T=1 \mid X=x)$.

### 5.3 Evaluation Metrics (`evaluation/`)
- **Qini Curve & Qini AUC:** Area between the model's cumulative incremental gains curve and the random targeting diagonal on the held-out `test` set.
- **Uplift@k:** Observed incremental conversion/spend rate in the top $k \in \{10\%, 20\%, 30\%\}$ ranked segments.
- **Expected Net Profit Simulation (`business_value.py`):** Given configurable `contact_cost_usd` (e.g., `$0.15` per email/promo cost) and `gross_margin` (e.g., `0.40`), compare net incremental profit of:
  1. Target No One
  2. Target Everyone (Blanket Campaign)
  3. Target Top-$k\%$ by Baseline Propensity Model
  4. Target Positive-Net-Value Users ($\hat{\tau}_{\text{spend}}(x) \cdot \text{margin} - \text{cost} > 0$) via Best Uplift Model.

---

## 6. Inference Service & API Contract (`api/`)

- Load serialized model artifact (`artifacts/model_bundle.joblib`) and config once on startup using FastAPI `lifespan`.
- **Endpoints:**
  - `GET /health` -> `{"status": "ok", "model_type": "...", "model_version": "..."}`
  - `POST /predict` -> Accepts single customer pre-treatment payload:
    ```json
    {
      "recency": 4,
      "history": 142.50,
      "mens": 1,
      "womens": 0,
      "zip_code": "Suburban",
      "newbie": 0,
      "channel": "Web"
    }
    ```
    Returns:
    ```json
    {
      "predicted_visit_uplift": 0.0642,
      "predicted_spend_uplift": 0.85,
      "expected_net_value": 0.19,
      "should_target": true,
      "segment_tag": "persuadable"
    }
    ```
  - `POST /predict/batch` -> Accepts list of customer payloads (max 1,000 per request).

---

## 7. Milestones & Acceptance Criteria

- **Milestone 1 (Data & SQL Layer):** `docker-compose up -d db` starts PostgreSQL 16, `scripts/setup_db.py` loads all 64,000 rows, creates `ab_experiment_metrics` and `ml_features`, and `pytest tests/test_sql_and_features.py` passes (verifying SQL == Python feature parity).
- **Milestone 2 (A/B Inference & CUPED):** `scripts/run_ab_analysis.py` outputs valid SRM check ($p > 0.01$), covariate balance ($|\text{SMD}| < 0.10$), CUPED variance reduction %, and 95% CIs.
- **Milestone 3 (Uplift Modeling & Qini):** `scripts/train.py` and `scripts/evaluate.py` train Baseline, T-Learner, and X-Learner, demonstrating higher Qini AUC and higher net incremental profit than both Blanket Targeting and Baseline Propensity on the held-out test set.
- **Milestone 4 (Production API & CI):** `docker-compose up --build` serves `/health` and `/predict` cleanly, and `.github/workflows/ci.yaml` runs `ruff` and full `pytest` suite green.


## 8. Repository Structure

```text
causal-uplift-engine/
├── .github/
│   └── workflows/
│       └── ci.yaml                  # Run ruff + pytest (using DuckDB) on every push
├── configs/
│   └── config.yaml                  # Experiment, split, model, and unit-economics settings
├── data/
│   └── .gitkeep                     # hillstrom.csv (ignored in .gitignore)
├── sql/
│   ├── 01_schema_and_load.sql       # Create raw_hillstrom table with CHECK constraints
│   ├── 02_ab_experiment_metrics.sql # Create ab_experiment_metrics view (lift, ARPU, AOV)
│   └── 03_ml_features.sql           # Create leak-free ml_features table
├── src/
│   ├── __init__.py
│   ├── config.py                    # Load and validate YAML config with Pydantic
│   ├── db/
│   │   └── connector.py             # Unified SQL runner for PostgreSQL and DuckDB
│   ├── experiment/
│   │   ├── srm.py                   # Sample Ratio Mismatch (Chi-Square) & covariate balance
│   │   ├── cuped.py                 # CUPED variance reduction using pre-experiment history
│   │   └── inference.py             # ATE, Welch's t-test, and 95% confidence intervals
│   ├── features/
│   │   └── transforms.py            # Deterministic feature engineering shared with API
│   ├── models/
│   │   ├── baseline.py              # Standard response model P(Y=1|X) for comparison
│   │   ├── t_learner.py             # T-Learner meta-model (LightGBM / XGBoost)
│   │   └── x_learner.py             # X-Learner meta-model with propensity weighting
│   ├── evaluation/
│   │   ├── metrics.py               # Qini curve, Qini AUC, and Uplift@k
│   │   └── business_value.py        # Net incremental profit simulation across strategies
│   └── inference/
│       └── predictor.py             # Load model bundle and make targeting decisions
├── scripts/
│   ├── setup_db.py                  # Download data and run sql/ pipeline in order
│   ├── run_ab_analysis.py           # Run statistical tests and save JSON/MD report
│   ├── train.py                     # Train Baseline, T-Learner, and X-Learner models
│   └── evaluate.py                  # Evaluate models on held-out test set & save plots
├── api/
│   ├── app.py                       # FastAPI service (/health, /predict, /predict/batch)
│   └── schemas.py                   # Pydantic request/response contracts
├── tests/
│   ├── test_sql_and_features.py     # Verify SQL == Python feature parity & no leakage
│   ├── test_ab_stats.py             # Unit tests for SRM, CUPED, and confidence intervals
│   ├── test_uplift_models.py        # Shape, prediction, and Qini AUC tests
│   └── test_api.py                  # FastAPI endpoint tests
├── artifacts/                       # Saved model bundles and reports (ignored in git)
├── Dockerfile                       # Slim CPU-only production image for FastAPI
├── docker-compose.yml               # Local stack: PostgreSQL 16 + FastAPI
├── pyproject.toml                   # Project dependencies managed via uv
├── SPEC.md                          # Engineering specification
└── README.md                        # Experiment findings, Qini results, and setup guide