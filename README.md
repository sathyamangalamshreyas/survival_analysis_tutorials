# ⏳ Survival Analysis Tutorials








A hands-on collection of **three reactive [Marimo](https://www.google.com/search?q=https%3A%2F%2Fmarimo.io%2F) notebooks** exploring statistical, machine learning, and gradient-boosted approaches to **survival analysis** (time-to-event modeling) across synthetic reliability data, clinical lung cancer survival, and telecom customer churn.

---

## 🎯 Overview

Survival analysis models the **time until an event of interest occurs**—such as equipment failure, patient mortality, or customer churn—while properly accounting for **right-censored observations** (subjects that have not experienced the event by the end of the observation window).

All projects in this repository are authored as reproducible Python **Marimo** notebooks (`.py`) managed with **[Pixi](https://www.google.com/search?q=https%3A%2F%2Fpixi.sh%2F)**.

| # | Project | Domain | Primary Libraries | Core Models | Evaluation Metrics |
|---|---------|--------|-------------------|-------------|--------------------|
| 1 | `pydata_survival_analysis_tutorial` | Synthetic Truck Fleet Reliability | `hazardous`, `lifelines`, `scikit-learn`, `scipy` | Kaplan-Meier, Dummy Linear Baseline, Cox PH (`LifelinesWrapper`), `SurvivalBoost` | Time-varying Brier Score, Integrated Brier Score (IBS), Concordance Index |
| 2 | `survival_lung_cancer` | Clinical / Healthcare | `lifelines`, `scikit-survival`, `scikit-learn` | Kaplan-Meier, Cox PH (+ PH test), Random Survival Forest, Gradient Boosting Classifier | Harrell's C-index, Uno's IPCW C-index, Cumulative Dynamic AUC, IBS, ROC AUC |
| 3 | `telco_cust_churn` | Customer Churn / Marketing | `lifelines`, `scikit-survival`, `optuna`, `phik` | Kaplan-Meier, Nelson-Aalen, Cox PH (`RFECV`), Random Survival Forest, Gradient Boosting Survival Analysis | C-index, Optuna CV C-index, Time-dependent Brier Score, IBS, Calibration & PDP |

---

## 📁 Repository Structure

```text
survival_analysis_tutorials/
├── pydata_survival_analysis_tutorial/
│   ├── assets/
│   │   ├── right_censored_data.png
│   │   └── survival_model_eval_briar_score.png
│   ├── scripts/
│   │   ├── __marimo__/session/
│   │   ├── dataset.py                      # Synthetic truck failure generator
│   │   ├── tutorial_1.py                   # Marimo notebook: Tutorial Part 1
│   │   └── utils.py                        # Evaluators, wrappers & hazard download helper
│   ├── .gitattributes
│   ├── pixi.lock
│   └── pixi.toml
├── survival_lung_cancer/
│   ├── __marimo__/session/
│   └── survival_analysis_ml_dl.py          # Marimo notebook: ML Survival Analysis
├── telco_cust_churn/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── telco_cust_churn_survival_model.py  # Marimo notebook: Telco Churn Survival
├── .gitattributes
├── .gitignore
├── LICENSE                                 # Apache-2.0 License
├── README.md
├── pixi-vscode-settings.json
├── pixi.lock
└── pixi.toml                               # Root workspace dependencies
```

---

## 🧪 Projects Breakdown

### 1. 🚚 PyData Survival Analysis Tutorial (`pydata_survival_analysis_tutorial`)

An introduction to survival modeling and right-censored evaluation using a **synthetic truck failure dataset** spanning 10 years (`3,650` days).

- **Notebook:** `pydata_survival_analysis_tutorial/scripts/tutorial_1.py` (*Survival Analysis Tutorial Part 1*)
- **Supporting Modules:**
  - `scripts/dataset.py` — Generates synthetic data for 5 truck models (`RA`, `C1`, `C2`, `RB`, `C3`) across 2 brands (`Robusta`, `Cheapz`), with features such as `driver_skill`, `truck_model`, `usage_rate`, `brand`, `ux`, `material_quality`, and `assembly_quality`. Simulates competing Weibull hazards (`assembly_hazards`, `operational_hazards`, `fatigue_hazards`) with `uniform_censoring`.
  - `scripts/utils.py` — Implements `SurvivalAnalysisEvaluator`, `LifelinesWrapper`, `survival_to_risk_estimate`, `patch_pipeline`, and `download_theoretical_hazards`.
- **Models & Workflow:**
  - Non-parametric survival curves via `KaplanMeierFitter` (overall and stratified by brand/group)
  - Dummy linear survival estimator baseline
  - Penalized Cox Proportional Hazards model via `LifelinesWrapper(CoxPHFitter(penalizer=1e-4))`
  - Gradient-boosted survival with `hazardous`'s `SurvivalBoost` (`n_iter=100`, `learning_rate=0.1`, `max_leaf_nodes=5` and `max_leaf_nodes=31`)
- **Evaluation:** Time-varying Brier Score (`brier_score_survival`), Integrated Brier Score (`integrated_brier_score_survival`), and Concordance Index (`concordance_index`).
- **Assets Included:** `assets/right_censored_data.png` and `assets/survival_model_eval_briar_score.png`.
- **Data Note:** `tutorial_1.py` loads parquet files (`truck_failure_events`, `truck_failure_events_uncensored`, `truck_failure_features`, `truck_failure_100k_any_event`, `truck_failure_100k_features`) that are not committed to the repo. Theoretical hazard arrays (`truck_failure_10k_hazards.npz`) are downloaded via `utils.py` from the [soda-inria survival-analysis-benchmark release](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fsoda-inria%2Fsurvival-analysis-benchmark%2Freleases%2Fdownload%2Fjupytercon-2023-tutorial-data%2Ftruck_failure.zip).

---

### 2. 🫁 Lung Cancer Survival Analysis (`survival_lung_cancer`)

Applies classical statistical estimators and tree-based machine learning to a public lung cancer survival dataset, alongside a binary classification baseline.

- **Notebook:** `survival_lung_cancer/survival_analysis_ml_dl.py` (*Survival Analysis using Machine Learning and Deep Learning*)
- **Models & Workflow:**
  - `KaplanMeierFitter` (overall cohort and stratified by Random Survival Forest predicted risk quartiles)
  - `CoxPHFitter` with proportional hazards assumption checking (`proportional_hazard_test`)
  - `RandomSurvivalForest` evaluated with `StratifiedKFold` cross-validation and `permutation_importance`
  - `GradientBoostingClassifier(random_state=42)` as a binary classification baseline
- **Evaluation:** Cox PH `concordance_index_`, Harrell's C-index (`concordance_index_censored`), Uno's IPCW C-index (`concordance_index_ipcw`), Time-Dependent / Cumulative Dynamic AUC (`cumulative_dynamic_auc`, Mean TD-AUC), Integrated Brier Score (`integrated_brier_score`), and `roc_auc_score` (GBM baseline).
- **Notes:**
  - The notebook expects `./data/cancer.csv`, which is not included in the repository. Place the CSV in `survival_lung_cancer/data/cancer.csv` before running.
  - While the notebook title references Deep Learning and SHAP-based interpretation, the current script focuses on statistical and tree-based survival models (`lifelines` and `scikit-survival`) without deep learning or `shap` implementation cells.

---

### 3. 📉 Telco Customer Churn Survival Analysis (`telco_cust_churn`)

An end-to-end customer retention analysis modeling **time-to-churn** on the Telco Customer Churn dataset, featuring automated feature selection, hyperparameter tuning, calibration, and interpretability.

- **Notebook:** `telco_cust_churn/telco_cust_churn_survival_model.py` (*Customer Churn Survival Analysis*)
- **Dataset:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (included in `telco_cust_churn/`).
- **Models & Workflow:**
  - Exploratory data analysis with **`phik_matrix`** correlation
  - Non-parametric estimation using `KaplanMeierFitter` and `NelsonAalenFitter` (overall and segmented by categorical features)
  - `CoxPHSurvivalAnalysis(alpha=0.1)` with recursive feature elimination (`RFECV`)
  - `RandomSurvivalForest` tuned with **Optuna** (`optuna.create_study`) and inspected via `permutation_importance`
  - `GradientBoostingSurvivalAnalysis` tuned with **Optuna** (`optuna.create_study`) and inspected via `permutation_importance`
  - Diagnostics: Actual vs. predicted survival curves, survival probability calibration plots, and Partial Dependence Plots (PDP)
- **Evaluation:** Concordance Index (`concordance_index_censored`), Optuna CV C-index, time-dependent Brier Score (`brier_score`), and Integrated Brier Score (`integrated_brier_score`) compared against a Kaplan-Meier baseline.
- **Data Path Note:** The CSV is committed at `telco_cust_churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`, whereas the script reads `./data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Either move/copy the file into a `telco_cust_churn/data/` subfolder or update the path in the notebook before running.

---

## ⚙️ Tech Stack & Dependencies

Environment configuration is defined in the root `pixi.toml` (channel: `conda-forge`, configured platform: `osx-arm64`):

- **Core:** `python >=3.12,<3.14`, `numpy ~=2.4.0`, `pandas ~=3.1.0`, `tqdm ~=4.67.0`, `fastparquet >=2024.11.0`, `setuptools >=75.0`
- **Survival Analysis & ML:** `lifelines ~=0.30.0`, `scikit-survival ~=0.28.0`, `scikit-learn ~=1.9.0`, `hazardous ~=0.2.0`, `optuna >=5.1.0,<6`, `shap ~=0.54.1`
- **EDA & Visualization:** `matplotlib ~=3.11.0`, `seaborn ~=0.13.2`, `plotly >=7.2.0,<8`, `phik ~=0.12.5`
- **Notebooks:** `marimo ~=0.26.0`

---

## 🚀 Getting Started

### Prerequisites

Install [Pixi](https://www.google.com/search?q=https%3A%2F%2Fpixi.sh%2F) to manage the Python environment and lockfile reproducibly.

### 1. Clone the Repository

```bash
git clone https://github.com/sathyamangalamshreyas/survival_analysis_tutorials.git
cd survival_analysis_tutorials
```

### 2. Install Dependencies

```bash
pixi install
```

> **Note for Linux / Windows / Intel macOS users:** The root `pixi.toml` currently targets `osx-arm64`. If you are on another platform, add your platform with `pixi workspace platform add <platform>` (e.g., `linux-64`, `win-64`, `osx-64`) before running `pixi install`.

### 3. Run the Marimo Notebooks

Launch any project interactively in edit mode:

```bash
# Project 1: PyData Survival Analysis Tutorial
pixi run marimo edit pydata_survival_analysis_tutorial/scripts/tutorial_1.py

# Project 2: Lung Cancer Survival Analysis
pixi run marimo edit survival_lung_cancer/survival_analysis_ml_dl.py

# Project 3: Telco Customer Churn Survival Analysis
pixi run marimo edit telco_cust_churn/telco_cust_churn_survival_model.py
```

Or run a notebook as a read-only interactive app:

```bash
pixi run marimo run telco_cust_churn/telco_cust_churn_survival_model.py
```

---

## 📚 Sources & References

1. **Kobus Esterhuysen (LearnableLoop AI)** — [Customer Churn using Survival Analysis (Part 2) with scikit-survival](https://www.google.com/search?q=https%3A%2F%2Flearnableloopai.quarto.pub%2Fportfolio%2Fposts%2F2022-03-16_SurvivalAnalysis_scikit-survival%2FCustomer_Churn_using_scikit_survival.html)
2. **Olivier Grisel (PyData)** — [Predictive survival analysis with scikit-learn, scikit-survival and lifelines (YouTube)](https://www.google.com/search?q=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3Dgke0hNQMdT8)
3. **Olivier Grisel** — [survival-analysis-demo GitHub Repository](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fogrisel%2Fsurvival-analysis-demo%2Ftree%2Fmain)

---

## 📄 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

## 👤 Author

**Shreyas Sathyamangalam** — [@sathyamangalamshreyas](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fsathyamangalamshreyas)
