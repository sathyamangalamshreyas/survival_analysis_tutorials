import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Survival Analysis using Machine Learning and Deep Learning
    """)
    return


@app.cell
def _():
    # Import Libraries
    from unittest.mock import patch

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import proportional_hazard_test
    from sklearn import set_config
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sksurv.compare import compare_survival
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import (
        concordance_index_censored,
        concordance_index_ipcw,
        cumulative_dynamic_auc,
        integrated_brier_score,
    )
    from sksurv.nonparametric import kaplan_meier_estimator
    from sksurv.util import Surv

    return (
        CoxPHFitter,
        GradientBoostingClassifier,
        KaplanMeierFitter,
        LabelEncoder,
        RandomSurvivalForest,
        StratifiedKFold,
        Surv,
        clone,
        compare_survival,
        concordance_index_censored,
        concordance_index_ipcw,
        cumulative_dynamic_auc,
        integrated_brier_score,
        kaplan_meier_estimator,
        mo,
        np,
        patch,
        pd,
        permutation_importance,
        plt,
        proportional_hazard_test,
        roc_auc_score,
        set_config,
        sns,
        train_test_split,
    )


@app.cell
def _(set_config):
    set_config(display="text")
    return


@app.cell
def _(mo):
    mo.vstack(
      [
      mo.md(r"""

    This notebook demonstrates step-by-step survival analysis using Kaplan-Meier, Cox Proportional Hazards, Random Survival Forests, and SHAP-based interpretation using the public `cancer.csv` (lung cancer) dataset.

    Dataset Source: https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html
      """)
      ]
    )
    return


@app.cell
def _(mo):
    mo.vstack(
      [
        mo.md(r"""

          Here we load the lung cancer dataset (`./data/cancer.csv`) and clean it:

            - We drop the index column (`rownames`) and remap `status` from `{1: censored, 2: dead}` to `{0: censored, 1: event}`
            - We remove rows with missing values for key variables (`time`, `status`, `age`, `sex`, etc.)
            - We encode categorical / low-cardinality variables into a new `df_encoded` DataFrame so marimo tracks dependencies cleanly without mutating `df_clean` in place

          This is an important step, as clean data is required for accurate modeling.
        """
        )
      ]
    )
    return


@app.cell
def _(pd):
    df = pd.read_csv("./data/cancer.csv")

    df = df.drop(columns="rownames")

    df["status"] = df["status"].replace({2: 1, 1: 0})

    df.head()
    return (df,)


@app.cell
def _(df):
    print(df.shape)
    return


@app.cell
def _(df):
    print(df.columns)
    return


@app.cell
def _(df):
    df.info()
    return


@app.cell
def _(df):
    round(df.describe(include="all").T, 3)
    return


@app.cell
def _(df):
    # remove missing values (copy avoids SettingWithCopyWarning downstream)
    df_clean = df.dropna().copy()
    return (df_clean,)


@app.cell
def _(df_clean):
    # Select categorical / low-cardinality variables
    categorical_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_cols += [
        col
        for col in df_clean.columns
        if df_clean[col].dtype in ["int64", "float64"]
        and df_clean[col].nunique() <= 5
        and col not in ["status", "time"]
    ]
    return (categorical_cols,)


@app.cell
def _(categorical_cols):
    print(categorical_cols)
    return


@app.cell
def _(LabelEncoder, categorical_cols, df_clean):
    # Create a new DataFrame instead of mutating df_clean in place so marimo tracks the DAG edge
    df_encoded = df_clean.copy()
    for _col in categorical_cols:
        if df_encoded[_col].dtype in ["object", "category"]:
            _le = LabelEncoder()
            df_encoded[_col] = _le.fit_transform(df_encoded[_col].astype(str))
        else:
            # Preserve true numeric order for ordinal/binary numeric columns (e.g., sex, ph.ecog)
            _sorted_vals = sorted(df_encoded[_col].unique())
            _mapping = {val: idx for idx, val in enumerate(_sorted_vals)}
            df_encoded[_col] = df_encoded[_col].map(_mapping).astype(int)
    return (df_encoded,)


@app.cell
def _(Surv, df_encoded):
    # Define X and y for scikit-survival
    X = df_encoded.drop(columns=["status", "time"])
    y = Surv.from_dataframe(
      event="status",
      time="time",
      data=df_encoded,
    )
    return X, y


@app.cell
def _(mo):
    mo.vstack(
      [
      mo.md(r"""

      Step 3: Split the Data

      #### We now split the dataset into:

        - Features (X): These are the variables we use to predict the survival
          outcome (`age`, `sex`, `ph.karno`, `ph.ecog`, etc.)
        - Target (y): This includes the
          survival *time* and *status* (whether the event occurred or not)

        Then, we divide the data into training and testing sets (80% training, 20% testing) to evaluate the model's performance
      """)
      ]
    )
    return


@app.cell
def _(X, train_test_split, y):
    X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, stratify=y["status"], random_state=42
    )
    return X_test, X_train, y_test, y_train


@app.cell
def _(mo):
    mo.vstack([
      mo.md(r"""

      #### Step 4: Kaplan-Meier Survival Curve

      The Kaplan-Meier estimator is a non-parametric statistic used to estimate the survival function from lifetime data.
      - We use it to visualize the
        probability of survival over time for the entire dataset
      - The plot shows how the survival probability decreases as
        time progresses

      This gives us an overall sense of the survival patterns in the dataset
      """)
      ]
    )
    return


@app.cell
def _(KaplanMeierFitter, df_encoded, plt):
    # Kaplan-Meier Estimator (Survival Curves)
    kmf = KaplanMeierFitter()

    # Fit the overall data
    kmf.fit(df_encoded["time"], event_observed=df_encoded["status"])
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    kmf.plot(ax=_ax)
    _ax.set_title("Kaplan-Meier Survival Curve")
    _ax.set_xlabel("Survival Time")
    _ax.set_ylabel("Survival Probability")
    _fig.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell
def _(mo):
    mo.vstack([
      mo.md(r"""
      **Step 5: Cox Proportional Hazards Model**

      The Cox Proportional Hazards Model is a regression model that is commonly used in
      Survival Analysis. It models the hazard (the risk of the event occurring) as a function
      of explanatory variables (like age, sex, and performance status)
      - The *duration_col* is the survival time
      - The *event_col* is the event status (whether the event happened or not)

      The model outputs **coefficients** that help us understand the relationship
      between each predictor and survival time. Note that this model is fit on the full cleaned
      cohort for descriptive inference and assumption checking rather than out-of-sample evaluation.
      """)
      ]
    )
    return


@app.cell
def _(CoxPHFitter, df_encoded):
    # Fit Cox model
    cph = CoxPHFitter()
    cph.fit(df_encoded, duration_col="time", event_col="status")
    return (cph,)


@app.cell
def _(cph, mo, np, pd, plt):
    # 1. Coefficient table
    summary_df = (
        cph.summary.reset_index()
        .rename(columns={"covariate": "Feature"})
        [["Feature", "coef", "exp(coef)", "se(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "z", "p"]]
    )

    coef_table = mo.ui.table(
        summary_df,
        selection=None,
        pagination=False,
        format_mapping={
            "coef": "{:.3f}".format,
            "exp(coef)": "{:.3f}".format,
            "se(coef)": "{:.3f}".format,
            "exp(coef) lower 95%": "{:.3f}".format,
            "exp(coef) upper 95%": "{:.3f}".format,
            "z": "{:.2f}".format,
            "p": lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}",
        },
        style_cell=lambda _row, col, val: (
            {"backgroundColor": "#e6f4ea", "fontWeight": "600"}
            if col == "p" and isinstance(val, float) and val < 0.05
            else {}
        ),
    )

    # 2. Model fit / log-likelihood ratio test table
    ll_test = cph.log_likelihood_ratio_test()
    neg_log2_p = -np.log2(ll_test.p_value) if ll_test.p_value > 0 else np.inf

    fit_df = pd.DataFrame([
        {"Metric": "Concordance", "Value": f"{cph.concordance_index_:.2f}"},
        {"Metric": "Partial AIC", "Value": f"{cph.AIC_partial_:.2f}"},
        {
            "Metric": "log-likelihood ratio test",
            "Value": f"{ll_test.test_statistic:.2f} on {int(ll_test.degrees_freedom)} df",
        },
        {"Metric": "-log2(p) of ll-ratio test", "Value": f"{neg_log2_p:.2f}"},
    ])

    fit_table = mo.ui.table(
        fit_df,
        selection=None,
        pagination=False,
        show_column_summaries=False,
    )

    # 3. Forest plot
    fig, ax = plt.subplots(figsize=(7, max(2.5, len(summary_df) * 0.45)))
    cph.plot(hazard_ratios=True, ax=ax)
    ax.set_title("Hazard Ratios (95% CI)")
    ax.set_xlabel("Hazard Ratio (exp(coef))")
    fig.tight_layout()
    plt.close(fig)

    # 4. Combine everything
    mo.vstack([
        mo.md("### 🔍 Cox Proportional Hazards Model Summary"),
        mo.hstack(
            [
                mo.stat(label="Observations", value=f"{cph._n_examples:,}"),
                mo.stat(label="Events", value=f"{int(cph.event_observed.sum()):,}"),
                mo.stat(label="Concordance", value=f"{cph.concordance_index_:.3f}"),
                mo.stat(label="Partial AIC", value=f"{cph.AIC_partial_:.2f}"),
                mo.stat(label="Log-Likelihood", value=f"{cph.log_likelihood_:.2f}"),
            ],
            justify="start",
            gap=1.5,
        ),
        mo.ui.tabs({
            "Summary & Fit": mo.vstack([coef_table, mo.md("#### Model Fit"), fit_table]),
            "Forest Plot": fig,
        }),
    ])
    return


@app.cell
def _(mo):
    mo.vstack([
      mo.md(r"""

      **Interpretation: Cox Proportional Hazards Model**

    The Cox model estimates the hazard (risk) *(exp(coef))* ratio for each covariate:
    - A hazard ratio > 1 means increased risk
    - A hazard ratio < 1 indicates protective effect
    - p-values < 0.05 suggest statistically significant predictors
      """)
      ]
    )
    return


@app.cell
def _(cph, df_encoded, mo, patch, plt, proportional_hazard_test):
    # 1. Run Schoenfeld residuals test for the table
    _ph_result = proportional_hazard_test(cph, df_encoded, time_transform="rank")

    _ph_df = (
        _ph_result.summary.reset_index()
        .rename(columns={"index": "Feature", "test_statistic": "Chi2", "p": "p-value"})
        [["Feature", "Chi2", "p-value", "-log2(p)"]]
    )
    _ph_df["Status"] = _ph_df["p-value"].apply(
        lambda p: "⚠️ Violation (p < 0.05)" if p < 0.05 else "✅ OK"
    )

    _ph_table = mo.ui.table(
        _ph_df,
        selection=None,
        pagination=False,
        format_mapping={
            "Chi2": "{:.3f}".format,
            "p-value": lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}",
            "-log2(p)": "{:.2f}".format,
        },
        style_cell=lambda _row, col, val: (
            {"backgroundColor": "#fce8e6", "color": "#a50e0e", "fontWeight": "600"}
            if col == "p-value" and isinstance(val, float) and val < 0.05
            else {}
        ),
    )

    # 2. Intercept plt.show() so marimo doesn't consume and close the figures early
    _schoenfeld_figs = []


    def _capture_show(*_args, **_kwargs):
        for num in plt.get_fignums():
            f = plt.figure(num)
            if f not in _schoenfeld_figs:
                f.set_size_inches(5.5, 3.5)
                f.tight_layout()
                _schoenfeld_figs.append(f)
            plt.close(f)


    with mo.capture_stdout(), patch("matplotlib.pyplot.show", side_effect=_capture_show):
        cph.check_assumptions(df_encoded, p_value_threshold=1.0, show_plots=True)

    _capture_show()

    _plot_rows = [
        mo.hstack(_schoenfeld_figs[i : i + 2], justify="start", gap=1.0)
        for i in range(0, len(_schoenfeld_figs), 2)
    ]

    # 3. Final expression renders directly as this cell's output
    mo.vstack([
        mo.md("### ⚖️ Proportional Hazards Assumption Check"),
        mo.md(
            "Tests whether each covariate's hazard ratio stays constant over time "
            "(`p < 0.05` flags a potential violation of proportional hazards)."
        ),
        _ph_table,
        mo.md("#### Scaled Schoenfeld Residuals"),
        *_plot_rows,
    ])
    return


@app.cell
def _(cph, mo):
    covariate_dropdown = mo.ui.dropdown(
        options=list(cph.params_.index),
        value=cph.params_.index[0],
        label="Select Covariate:",
    )

    covariate_dropdown
    return (covariate_dropdown,)


@app.cell
def _(covariate_dropdown, cph, df_encoded, mo, np, plt):
    _cov = covariate_dropdown.value
    _series = df_encoded[_cov].dropna()

    # Pick clean comparison values automatically (unique levels for binary/low-cardinality, quantiles for continuous)
    if _series.nunique() <= 5:
        _values = sorted(_series.unique().tolist())
    else:
        _values = [round(float(v), 2) for v in np.quantile(_series, [0.10, 0.25, 0.50, 0.75, 0.90])]

    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    cph.plot_partial_effects_on_outcome(
        covariates=_cov,
        values=_values,
        cmap="coolwarm",
        ax=_ax,
    )
    _ax.set_title(f"Predicted Survival Curves by {_cov}")
    _ax.set_xlabel("Time")
    _ax.set_ylabel("Survival Probability S(t)")
    _ax.grid(True, linestyle="--", alpha=0.35)
    _fig.tight_layout()
    plt.close(_fig)

    mo.vstack([
        mo.md(f"### 📈 Partial Effects on Survival: `{_cov}`"),
        mo.md(
            "Compares predicted survival trajectories across representative values of "
            f"**{_cov}** while holding all other covariates at their baseline/mean values."
        ),
        _fig,
    ])
    return


@app.cell
def _(mo):
    mo.vstack(
      [
        mo.md(r"""
        ### Random Survival Forest

        We use a **Random Survival Forest (RSF)**, an ensemble learning method based on decision trees,
        for survival analysis.

        - RSF can model complex, non-linear relationships between
        features and survival time
        - We evaluate the model’s performance using Concordance Index (Harrell's & Uno's),
        time-dependent AUC (TD-AUC), and Integrated Brier Score (IBS)

        The higher the C-index / AUC (and lower the IBS), the better the model is at predicting survival outcomes

        **Why Random Survival Forest?**

        RSF is a tree-based ensemble model designed for survival analysis. It captures non-linear relationships and handles
        interactions between variables better than traditional Cox models
        """)
      ]
    )
    return


@app.cell
def _(RandomSurvivalForest, X_train, y_train):
    # Train RSF on training split only
    rsf = RandomSurvivalForest(
        n_estimators=100,
        min_samples_split=10,
        min_samples_leaf=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )

    rsf.fit(X_train, y_train)
    return (rsf,)


@app.cell
def _(mo):
    mo.vstack(
      [
      mo.md(r"""
      #### Cross-Validation (Training Split Only)
      """)
      ]
    )
    return


@app.cell
def _(mo):
    cv_controls = (
        mo.md("""
        ### Cross-Validation Settings
        - **Number of folds:** {n_splits}
        - **Evaluation time quantiles (%):** {quantiles}
        - **Random seed:** {seed}
        """)
        .batch(
            n_splits=mo.ui.slider(3, 10, value=5, show_value=True),
            quantiles=mo.ui.multiselect(
                options=["10", "25", "50", "75", "90"],
                value=["25", "50", "75"],
            ),
            seed=mo.ui.number(value=42, step=1),
        )
        .form(submit_button_label="Run Survival CV")
    )

    cv_controls
    return (cv_controls,)


@app.cell
def _(
    StratifiedKFold,
    X_train,
    clone,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    cv_controls,
    integrated_brier_score,
    mo,
    np,
    pd,
    rsf,
    y_train,
):
    mo.stop(
        cv_controls.value is None,
        mo.callout(
            "Configure your settings above and click **Run Survival CV** to start.",
            kind="info",
        ),
    )

    assert len(X_train) == len(
        y_train
    ), f"Mismatch: X_train={len(X_train)}, y_train={len(y_train)}"
    X_cv = X_train.reset_index(drop=True)
    y_cv = y_train

    _cfg = cv_controls.value
    _n_splits = int(_cfg["n_splits"])
    _q = sorted(int(q) for q in _cfg["quantiles"])
    _seed = int(_cfg["seed"])

    mo.stop(
        len(_q) < 2,
        mo.callout(
            "Please select at least **2** evaluation time quantiles so Integrated Brier Score can be computed.",
            kind="warn",
        ),
    )

    # Split ONLY the training set (X_cv, y_cv) so X_test/y_test never leak into CV
    skf = StratifiedKFold(n_splits=_n_splits, shuffle=True, random_state=_seed)
    fold_rows = []

    for fold_idx, (train_idx, val_idx) in mo.status.progress_bar(
        enumerate(skf.split(X_cv, y_cv["status"]), start=1),
        total=_n_splits,
        title="Evaluating Random Survival Forest",
        subtitle="Fitting folds & computing survival metrics...",
        completion_title="Cross-Validation Complete",
    ):
        X_train_cv, X_val_cv = X_cv.iloc[train_idx], X_cv.iloc[val_idx]
        y_train_cv, y_val_cv = y_cv[train_idx], y_cv[val_idx]

        # Compute evaluation times strictly from the fold's training events (no leakage across folds)
        eval_times = np.percentile(y_train_cv["time"][y_train_cv["status"]], _q)
        eval_times = np.unique(eval_times)

        # Guard against times outside either the training or validation follow-up support
        upper_bound = min(y_train_cv["time"].max(), y_val_cv["time"].max())
        lower_bound = y_val_cv["time"].min()
        valid_times = eval_times[(eval_times >= lower_bound) & (eval_times < upper_bound)]

        if len(valid_times) < 2:
            # Fallback to evenly spaced interior points if quantile times collapse at fold boundary
            valid_times = np.linspace(lower_bound, upper_bound, num=max(2, len(_q) + 2))[1:-1]

        model = clone(rsf)
        model.fit(X_train_cv, y_train_cv)
        val_risk_scores = model.predict(X_val_cv)

        harrell_c = concordance_index_censored(
            y_val_cv["status"], y_val_cv["time"], val_risk_scores
        )[0]

        # Set tau strictly below the max follow-up of both folds to prevent IPCW boundary errors
        tau = float(upper_bound) - 1e-6 if y_val_cv["time"].max() >= y_train_cv["time"].max() else None
        uno_c = concordance_index_ipcw(
            y_train_cv, y_val_cv, val_risk_scores, tau=tau
        )[0]

        _, mean_td_auc = cumulative_dynamic_auc(
            y_train_cv, y_val_cv, val_risk_scores, valid_times
        )

        surv_funcs = model.predict_survival_function(X_val_cv)
        surv_probs = np.asarray([[fn(t) for t in valid_times] for fn in surv_funcs])
        ibs = integrated_brier_score(y_train_cv, y_val_cv, surv_probs, valid_times)

        fold_rows.append({
            "Fold": f"Fold {fold_idx}",
            "Events (Val)": int(y_val_cv["status"].sum()),
            "Harrell C": float(harrell_c),
            "Uno C": float(uno_c),
            "Mean TD-AUC": float(mean_td_auc),
            "IBS": float(ibs),
        })

    results_df = pd.DataFrame(fold_rows)
    return (results_df,)


@app.cell
def _(mo, pd, results_df):
    summary_df1 = pd.DataFrame([
        {
            "Metric": col,
            "Mean": results_df[col].mean(),
            "Std Dev": results_df[col].std(),
            "Min": results_df[col].min(),
            "Max": results_df[col].max(),
        }
        for col in ["Harrell C", "Uno C", "Mean TD-AUC", "IBS"]
    ])


    def _highlight_best(_row_id, col_name, value):
        if col_name in ("Harrell C", "Uno C", "Mean TD-AUC"):
            if value == results_df[col_name].max():
                return {"backgroundColor": "#dcfce7", "fontWeight": "bold"}
        if col_name == "IBS" and value == results_df[col_name].min():
            return {"backgroundColor": "#dcfce7", "fontWeight": "bold"}
        return {}


    kpi_cards = mo.hstack(
        [
            mo.stat(
                label="Mean TD-AUC",
                value=f"{results_df['Mean TD-AUC'].mean():.4f}",
                caption=f"± {results_df['Mean TD-AUC'].std():.4f}",
                bordered=True,
            ),
            mo.stat(
                label="Uno's C-Index",
                value=f"{results_df['Uno C'].mean():.4f}",
                caption=f"± {results_df['Uno C'].std():.4f}",
                bordered=True,
            ),
            mo.stat(
                label="Harrell's C-Index",
                value=f"{results_df['Harrell C'].mean():.4f}",
                caption=f"± {results_df['Harrell C'].std():.4f}",
                bordered=True,
            ),
            mo.stat(
                label="Integrated Brier (↓)",
                value=f"{results_df['IBS'].mean():.4f}",
                caption=f"± {results_df['IBS'].std():.4f}",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=1,
    )

    folds_table = mo.ui.table(
        data=results_df,
        label="Per-Fold Validation Metrics (best fold highlighted in green)",
        format_mapping={
            "Harrell C": "{:.4f}".format,
            "Uno C": "{:.4f}".format,
            "Mean TD-AUC": "{:.4f}".format,
            "IBS": "{:.4f}".format,
        },
        style_cell=_highlight_best,
        pagination=False,
        selection="multi",
    )

    summary_table = mo.ui.table(
        data=summary_df1,
        label="Cross-Validation Summary Statistics",
        format_mapping={
            "Mean": "{:.4f}".format,
            "Std Dev": "{:.4f}".format,
            "Min": "{:.4f}".format,
            "Max": "{:.4f}".format,
        },
        pagination=False,
        selection=None,
    )

    mo.vstack([
        kpi_cards,
        mo.ui.tabs({
            "Per-Fold Breakdown": folds_table,
            "Summary Stats": summary_table,
        }),
    ])
    return


@app.cell
def _(X_test, concordance_index_censored, rsf, y_test):
    # Concordance Index on held-out test set
    c_index = concordance_index_censored(
        y_test["status"], y_test["time"], rsf.predict(X_test)
    )

    print(f"Hold-out Test Concordance Index (C-index): {c_index[0]:.4f}")
    print(
      f"\nInterpretation: A C-index of {c_index[0]:.4f} means that:"
      f"\nThe model correctly ranks patient survival times in approximately"
      f"\n{int(c_index[0]*100)}% of comparable patient pairs"
    )
    return


@app.cell
def _(X_test, pd, permutation_importance, plt, rsf, sns, y_test):
    perm_importance = permutation_importance(
        rsf, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )

    # Reshape raw repeat scores into a long DataFrame for Seaborn
    df_imp = pd.DataFrame(
        perm_importance.importances.T, columns=X_test.columns
    ).melt(var_name="Feature", value_name="Importance")

    # Order features by mean importance descending
    order = (
        df_imp.groupby("Feature")["Importance"]
        .mean()
        .sort_values(ascending=False)
        .index
    )

    sns.set_theme(style="whitegrid", context="notebook")
    fig1, ax1 = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=df_imp,
        x="Importance",
        y="Feature",
        order=order,
        hue="Feature",
        palette="viridis",
        legend=False,
        errorbar="sd",
        err_kws={"linewidth": 1.2, "color": "#333333"},
        capsize=0.15,
        ax=ax1,
    )

    ax1.axvline(0, color="#666666", linestyle="--", linewidth=1)
    ax1.set_xlabel("Mean Decrease in C-index")
    ax1.set_ylabel("")
    ax1.set_title("Random Survival Forest: Permutation Feature Importance", fontweight="bold", pad=12)
    sns.despine(left=True, bottom=True)
    fig1.tight_layout()
    plt.close(fig1)
    fig1
    return


@app.cell
def _(mo):
    mo.vstack([
      mo.md(r"""

      **Interpretation: Random Survival Forest (RSF)**

      Random Survival Forests are non-parametric models ideal for
      capturing complex interactions
      - Uses an ensemble of decision trees to model survival
      - Concordance Index (C-index) is a measure of predictive accuracy (closer to 1 is better)
      """)
      ]
    )
    return


@app.cell
def _(
    X_test,
    compare_survival,
    kaplan_meier_estimator,
    np,
    pd,
    plt,
    rsf,
    sns,
    y_test,
):
    # 1. Predict risk scores on hold-out test set (higher score = higher risk / shorter survival)
    risk_scores = rsf.predict(X_test)
    group_labels = ["Q1 (Lowest Risk)", "Q2 (Low-Med Risk)", "Q3 (Med-High Risk)", "Q4 (Highest Risk)"]
    _bins = pd.qcut(risk_scores, q=4, labels=False, duplicates="drop")
    _n_bins = int(_bins.max()) + 1
    active_labels = group_labels[:_n_bins]
    risk_groups = pd.Categorical.from_codes(_bins, categories=active_labels, ordered=True)

    # Automatically read event and time field names from y_test structured array
    event_field, time_field = y_test.dtype.names
    events = y_test[event_field].astype(bool)
    times = y_test[time_field]

    # 2. Compute log-rank test p-value across the risk groups
    _, p_value = compare_survival(y_test, risk_groups)

    # 3. Build a tidy DataFrame of KM curves + 95% CIs per risk group
    km_records = []
    for group in active_labels:
        mask = risk_groups == group
        t, surv_prob, conf_int = kaplan_meier_estimator(
            events[mask], times[mask], conf_type="log-log"
        )
        # Prepend t=0, S(0)=1.0 so curves start cleanly at the top-left
        t = np.insert(t, 0, 0.0)
        surv_prob = np.insert(surv_prob, 0, 1.0)
        ci_low = np.insert(conf_int[0], 0, 1.0)
        ci_high = np.insert(conf_int[1], 0, 1.0)

        n_group = mask.sum()
        n_events = events[mask].sum()
        label_with_counts = f"{group} (n={n_group}, events={n_events})"

        for ti, si, lo, hi in zip(t, surv_prob, ci_low, ci_high):
            km_records.append({
                "Time": ti,
                "Survival": si,
                "CI_Low": lo,
                "CI_High": hi,
                "Risk Group": label_with_counts,
            })

    df_km = pd.DataFrame(km_records)

    # 4. Plot with Seaborn styling
    sns.set_theme(style="whitegrid", context="notebook")
    palette = sns.color_palette("viridis_r", n_colors=len(active_labels))
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    for (group_name, grp_df), color in zip(df_km.groupby("Risk Group", sort=False), palette):
        ax2.step(grp_df["Time"], grp_df["Survival"], where="post", label=group_name, color=color, linewidth=2.2)
        ax2.fill_between(
            grp_df["Time"], grp_df["CI_Low"], grp_df["CI_High"],
            step="post", color=color, alpha=0.15
        )

    # Useful clinical/statistical callouts
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1)
    ax2.text(df_km["Time"].max() * 0.02, 0.515, "Median survival (50%)", color="#666666", fontsize=9)

    p_text = f"Log-rank p = {p_value:.2e}" if p_value < 0.001 else f"Log-rank p = {p_value:.4f}"
    # Fixed: use ax2.transAxes (not closed Cox forest plot's ax.transAxes)
    ax2.text(
        0.98, 0.04, p_text,
        transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    ax2.set_ylim(0, 1.03)
    ax2.set_xlim(left=0)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Survival Probability")
    ax2.set_title("Kaplan-Meier Survival Curves by RSF Predicted Risk Quartile", fontweight="bold", pad=12)
    ax2.legend(title="RSF Risk Stratification", frameon=True, loc="lower left")
    sns.despine()
    fig2.tight_layout()
    plt.close(fig2)
    fig2
    return


@app.cell
def _(mo):
    mo.vstack([
      mo.md(r"""
      ### Step 7: Gradient Boosting Machine

      **Gradient Boosting Machine (GBM)** is a standard binary classification baseline that builds
      an ensemble of weak learners (decision trees). Unlike Cox PH and RSF, it ignores censoring and
      survival time, so it is evaluated with standard ROC-AUC on predicted probabilities.
      """)
      ]
    )
    return


@app.cell
def _(
    GradientBoostingClassifier,
    X_test,
    X_train,
    roc_auc_score,
    y_test,
    y_train,
):
    gbm = GradientBoostingClassifier(random_state=42)
    gbm.fit(X_train, y_train["status"])
    # Fixed: use predicted probabilities for ROC-AUC rather than hard class predictions
    gbm_probs = gbm.predict_proba(X_test)[:, 1]
    gbm_auc = roc_auc_score(y_test["status"], gbm_probs)

    print(f"Gradient Boosting Machine ROC-AUC: {gbm_auc:.4f}")
    return


if __name__ == "__main__":
    app.run()
