import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    import math
    import warnings

    import marimo as mo
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
    import optuna
    import pandas as pd
    import seaborn as sns
    from cycler import cycler
    from lifelines import KaplanMeierFitter, NelsonAalenFitter
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from optuna.visualization import (
        plot_optimization_history,
        plot_param_importances,
        plot_slice,
    )
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_selection import RFECV
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import (
        StratifiedKFold,
        cross_val_score,
        train_test_split,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sksurv.datasets import get_x_y
    from sksurv.ensemble import (
        GradientBoostingSurvivalAnalysis,
        RandomSurvivalForest,
    )
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import (
        brier_score,
        concordance_index_censored,
        integrated_brier_score,
    )
    from sksurv.nonparametric import kaplan_meier_estimator, nelson_aalen_estimator
    import phik


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    #### Cutomer Churn Survival Analysis
    """)
    return


@app.cell
def _():
    # Apply settings
    warnings.filterwarnings(action="ignore", category=FutureWarning)
    warnings.filterwarnings(action="ignore", category=Warning)

    # Catppuccin Mocha palette
    MOCHA = {
        "base": "#1e1e2e",      # editor/figure background
        "mantle": "#181825",    # subtle recessed surface (legends, callouts)
        "surface0": "#313244",  # faint gridlines
        "surface1": "#45475a",  # spines & subtle borders
        "overlay0": "#6c7086",  # minor annotations / baseline references
        "subtext0": "#a6adc8",  # tick labels & secondary text
        "text": "#cdd6f4",      # titles, axis labels, primary text
        # Accents ordered for contrast across multi-curve survival plots
        "cycle": [
            "#89b4fa",  # Blue (primary / overall cohort)
            "#fab387",  # Peach (warm contrast vs Blue)
            "#a6e3a1",  # Green (low risk / retained)
            "#f38ba8",  # Red (high risk / churn)
            "#cba6f7",  # Mauve
            "#94e2d5",  # Teal
            "#f9e2af",  # Yellow
            "#74c7ec",  # Sapphire
        ],
    }

    def apply_catppuccin_mocha() -> LinearSegmentedColormap:
        """Apply Catppuccin Mocha styling globally to seaborn and matplotlib."""
        # Set seaborn base first so custom rcParams override it cleanly
        sns.set_theme(
            style="darkgrid",
            context="notebook",
            palette=MOCHA["cycle"],
            font_scale=1.05,
        )

        mpl.rcParams.update({
            # Resolution & sizing (replaces %config InlineBackend.figure_format='retina')
            "figure.figsize": (10.5, 5.8),
            "figure.dpi": 144,
            "savefig.dpi": 200,
            "figure.constrained_layout.use": True,

            # Surfaces (use opaque Mocha Base so exports stay readable)
            "figure.facecolor": MOCHA["base"],
            "axes.facecolor": MOCHA["base"],
            "savefig.facecolor": MOCHA["base"],
            "savefig.edgecolor": MOCHA["base"],

            # Axes & spines (despined top/right for less clutter)
            "axes.edgecolor": MOCHA["surface1"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlesize": 13.5,
            "axes.titlepad": 12,
            "axes.labelcolor": MOCHA["text"],
            "axes.labelsize": 11,
            "axes.labelpad": 8,
            "axes.prop_cycle": cycler(color=MOCHA["cycle"]),

            # Subtle gridlines (easy to read survival % without fighting step lines)
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": MOCHA["surface0"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.85,

            # Typography & ticks (soft hierarchy: bright titles, muted ticks)
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
            "text.color": MOCHA["text"],
            "xtick.color": MOCHA["subtext0"],
            "ytick.color": MOCHA["subtext0"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,

            # Lines & patches (crisp step transitions for KM / Nelson-Aalen)
            "lines.linewidth": 2.2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 5.5,
            "patch.edgecolor": MOCHA["base"],
            "patch.linewidth": 0.6,

            # Legend (clean card sitting above curves without harsh white box)
            "legend.frameon": True,
            "legend.facecolor": MOCHA["mantle"],
            "legend.edgecolor": MOCHA["surface1"],
            "legend.framealpha": 0.92,
            "legend.fontsize": 9.5,
            "legend.title_fontsize": 10,
            "legend.borderpad": 0.55,
            "legend.handlelength": 1.8,
            "legend.labelcolor": MOCHA["text"],

            # Error / CI handling
            "errorbar.capsize": 3,
        })

        # Sequential colormap for heatmaps / correlation matrices
        return LinearSegmentedColormap.from_list(
            "catppuccin_mocha_seq",
            [MOCHA["surface0"], "#45475a", "#89b4fa", "#94e2d5", "#f9e2af"],
        )

    mocha_cmap = apply_catppuccin_mocha()
    return MOCHA, mocha_cmap


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Import Data
      """)
      ]
    )
    return


@app.cell
def _():
    df = pd.read_csv("./data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    df.head()
    return (df,)


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Data Understanding
      """)
      ]
    )
    return


@app.cell
def _(df):
    print(df.shape)
    return


@app.cell
def _(df):
    df.info()
    return


@app.cell
def _(df):
    # Convert "TotalCharges" to float64

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df.head()
    return


@app.function
def summarize_df(df):
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    summary = pd.DataFrame({
        'Data Type': df.dtypes.astype(str),
        'Missing Count': df.isnull().sum(),
        'Missing %': (df.isnull().sum() / len(df) * 100).round(2),
        'Unique Values': df.nunique(),
        'Sample Value 1': df.iloc[0] if len(df) > 0 else np.nan,
        'Sample Value 2': df.iloc[1] if len(df) > 1 else np.nan,
    })

    desc = df.describe(include='all').T
    stat_cols = [c for c in ['mean', 'std', 'min', '50%', 'max', 'top', 'freq'] if c in desc.columns]

    # Round numeric values to 3 decimal places while preserving strings/dates in min/max/top
    for col in ['mean', 'std', 'min', '50%', 'max']:
        if col in desc.columns:
            desc[col] = desc[col].apply(
                lambda x: round(x, 3) if isinstance(x, (int, float, np.number)) and pd.notnull(x) else x
            )

    summary = summary.join(desc[stat_cols])

    return summary


@app.class_definition
@pd.api.extensions.register_dataframe_accessor("eda")
class EDAAccessor:
  def __init__(self, pandas_obj):
    self._obj = pandas_obj

  def summary(self):
    return summarize_df(self._obj)


@app.cell
def _(df):
    df.eda.summary()
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### EDA - Data Visualization
      """)
      ]
    )
    return


@app.cell
def _(MOCHA):
    def plot_churn_hist(
        df: pd.DataFrame,
        col: str,
        *,
        title: str,
        xlabel: str,
        bins: int = 24,
        value_fmt: str = "{:,.0f}",
        unit_suffix: str = "",
        unit_prefix: str = "",
        x_currency: bool = False,
    ) -> plt.Figure:
        """Plot a Catppuccin Mocha histogram split by Churn with median reference lines."""
        c_retained = MOCHA["cycle"][2]  # "#a6e3a1" (Green)
        c_churned = MOCHA["cycle"][3]   # "#f38ba8" (Red)

        # Coerce safely (TotalCharges in Telco Churn contains blank strings for tenure == 0)
        plot_df = df[[col, "Churn"]].copy()
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
        plot_df = plot_df.dropna(subset=[col, "Churn"])

        # Rename hue values so legend labels are self-explanatory
        status_map = {"No": "Retained", "Yes": "Churned"}
        plot_df["Status"] = plot_df["Churn"].map(status_map)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        sns.histplot(
            data=plot_df,
            x=col,
            hue="Status",
            hue_order=["Retained", "Churned"],
            palette={"Retained": c_retained, "Churned": c_churned},
            bins=bins,
            multiple="layer",
            edgecolor=MOCHA["base"],
            linewidth=0.6,
            alpha=0.5,
            ax=ax,
        )

        # Median reference lines
        med_retained = plot_df.loc[plot_df["Status"] == "Retained", col].median()
        med_churned = plot_df.loc[plot_df["Status"] == "Churned", col].median()

        ax.axvline(
            med_retained,
            color=c_retained,
            linestyle="--",
            linewidth=2.2,
            label=f"Retained Median ({unit_prefix}{value_fmt.format(med_retained)}{unit_suffix})",
        )
        ax.axvline(
            med_churned,
            color=c_churned,
            linestyle="--",
            linewidth=2.2,
            label=f"Churned Median ({unit_prefix}{value_fmt.format(med_churned)}{unit_suffix})",
        )

        if x_currency:
            ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

        # Clean title & axis labels (extra pad leaves breathing room for the legend bar)
        ax.set_title(title, pad=36)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of Customers")

        # Rebuild legend cleanly above the plot so it never covers bars or spikes
        handles, labels = ax.get_legend_handles_labels()
        # Combine seaborn's auto-legend handles (if present) with the axvline handles
        sns_legend = ax.get_legend()
        if sns_legend is not None:
            all_handles = list(sns_legend.legend_handles) + handles
            all_labels = [t.get_text() for t in sns_legend.get_texts()] + labels
            sns_legend.remove()
        else:
            all_handles, all_labels = handles, labels

        ax.legend(
            all_handles,
            all_labels,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=4,
            frameon=True,
            columnspacing=1.2,
            handletextpad=0.5,
        )

        return fig

    return (plot_churn_hist,)


@app.cell
def _(df, plot_churn_hist):
    chart_specs = {
        "Tenure": dict(
            col="tenure",
            title="Telco Customer Tenure Distribution by Churn Status",
            xlabel="Tenure (Months)",
            bins=24,
            value_fmt="{:.0f}",
            unit_suffix=" mos",
        ),
        "Monthly Charges": dict(
            col="MonthlyCharges",
            title="Monthly Charges Distribution by Churn Status",
            xlabel="Monthly Charges ($)",
            bins=24,
            value_fmt="{:.2f}",
            unit_prefix="$",
            x_currency=True,
        ),
        "Total Charges": dict(
            col="TotalCharges",
            title="Total Charges Distribution by Churn Status",
            xlabel="Total Charges ($)",
            bins=30,
            value_fmt="{:,.0f}",
            unit_prefix="$",
            x_currency=True,
        ),
    }

    mo.ui.tabs({
        label: plot_churn_hist(df, **spec)
        for label, spec in chart_specs.items()
    })
    return


@app.cell
def _(MOCHA, df):
    def plot_churn_breakdown(df: pd.DataFrame) -> plt.Figure:
        """Plot a horizontal bar chart of overall Churn proportion and counts."""
        c_retained = MOCHA["cycle"][2]  # "#a6e3a1" (Green)
        c_churned = MOCHA["cycle"][3]   # "#f38ba8" (Red)

        counts = df["Churn"].value_counts()
        props = df["Churn"].value_counts(normalize=True)

        # Bottom-to-top order for barh so Retained appears on top
        order = ["Yes", "No"]
        labels = ["Churned (Yes)", "Retained (No)"]
        colors = [c_churned, c_retained]
        values = [props.get(k, 0.0) for k in order]
        raw_counts = [counts.get(k, 0) for k in order]

        # Shorter height suits a 2-bar chart inside marimo
        fig, ax = plt.subplots(figsize=(10.5, 3.2))

        bars = ax.barh(
            labels,
            values,
            height=0.52,
            color=colors,
            edgecolor=MOCHA["base"],
            linewidth=0.8,
            alpha=0.88,
        )

        # Direct labels: percentage + exact count
        for bar, pct, n in zip(bars, values, raw_counts):
            ax.text(
                bar.get_width() + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{pct * 100:.1f}%  (n = {n:,})",
                va="center",
                ha="left",
                color=MOCHA["text"],
                fontsize=10.5,
                fontweight="bold",
            )

        # Switch global y-grid to x-grid for horizontal bars
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlim(0, 1.0)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.set_xlabel("Share of Customers")
        ax.set_title(f"Customer Churn Overview (Total n = {counts.sum():,})", pad=14)
        ax.tick_params(axis="y", labelsize=10.5, colors=MOCHA["text"])

        return fig


    plot_churn_breakdown(df)
    return


@app.cell
def _(MOCHA, df):
    def plot_monthly_charges_kde(df: pd.DataFrame) -> plt.Figure:
        """Plot overlapping KDE density curves of MonthlyCharges by Churn status."""
        c_retained = MOCHA["cycle"][2]  # "#a6e3a1" (Green)
        c_churned = MOCHA["cycle"][3]   # "#f38ba8" (Red)

        plot_df = df[["MonthlyCharges", "Churn"]].dropna()
        retained = plot_df.loc[plot_df["Churn"] == "No", "MonthlyCharges"]
        churned = plot_df.loc[plot_df["Churn"] == "Yes", "MonthlyCharges"]

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        # fill=True replaces deprecated shade=True; cut=0 avoids negative $ tails
        sns.kdeplot(
            retained,
            color=c_retained,
            fill=True,
            alpha=0.28,
            linewidth=2.3,
            cut=0,
            label="Retained",
            ax=ax,
        )
        sns.kdeplot(
            churned,
            color=c_churned,
            fill=True,
            alpha=0.28,
            linewidth=2.3,
            cut=0,
            label="Churned",
            ax=ax,
        )

        # Median reference lines
        med_retained = retained.median()
        med_churned = churned.median()

        ax.axvline(
            med_retained,
            color=c_retained,
            linestyle="--",
            linewidth=2.0,
            label=f"Retained Median (${med_retained:.2f})",
        )
        ax.axvline(
            med_churned,
            color=c_churned,
            linestyle="--",
            linewidth=2.0,
            label=f"Churned Median (${med_churned:.2f})",
        )

        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
        ax.set_xlabel("Monthly Charges ($)")
        ax.set_ylabel("Density")
        ax.set_title("Monthly Charges Density by Churn Status", pad=36)

        # Subtle bottom margin for clean baseline
        ax.set_ylim(bottom=0)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=4,
            frameon=True,
            columnspacing=1.2,
            handletextpad=0.5,
        )

        return fig


    plot_monthly_charges_kde(df)
    return


@app.cell
def _():
    FEATURE_OPTIONS = {
        "Contract": "Contract",
        "Gender": "gender",
        "Senior Citizen": "SeniorCitizen",
        "Partner": "Partner",
        "Dependents": "Dependents",
        "Paperless Billing": "PaperlessBilling",
        "Payment Method": "PaymentMethod",
        "Phone Service": "PhoneService",
        "Multiple Lines": "MultipleLines",
        "Internet Service": "InternetService",
        "Online Security": "OnlineSecurity",
        "Online Backup": "OnlineBackup",
        "Device Protection": "DeviceProtection",
        "Tech Support": "TechSupport",
        "Streaming TV": "StreamingTV",
        "Streaming Movies": "StreamingMovies",
    }

    churn_feature_dd = mo.ui.dropdown(
        options=FEATURE_OPTIONS,
        value="Contract",
        label="Compare Churn by:",
    )

    churn_feature_dd
    return (churn_feature_dd,)


@app.cell
def _(MOCHA, churn_feature_dd, df):
    def plot_churn_crosstab(df: pd.DataFrame, col: str, label: str) -> plt.Figure:
        """Plot a horizontal 100% stacked bar chart of Churn vs. a categorical feature."""
        c_retained = MOCHA["cycle"][2]  # "#a6e3a1" (Green)
        c_churned = MOCHA["cycle"][3]   # "#f38ba8" (Red)

        plot_df = df[[col, "Churn"]].dropna().copy()

        # Map numeric binary SeniorCitizen to readable labels
        if col == "SeniorCitizen":
            plot_df[col] = plot_df[col].map({0: "No (Non-Senior)", 1: "Yes (Senior)"})

        counts = pd.crosstab(plot_df[col], plot_df["Churn"])
        for status in ("No", "Yes"):
            if status not in counts.columns:
                counts[status] = 0
        counts = counts[["No", "Yes"]]

        props = counts.div(counts.sum(axis=1), axis=0)
        totals = counts.sum(axis=1)

        # Sort so the highest-churn category appears at the top
        order = props["Yes"].sort_values(ascending=True).index
        props = props.loc[order]
        totals = totals.loc[order]

        fig_h = max(3.4, 1.5 + 0.85 * len(props))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        y_labels = [str(idx) for idx in props.index]

        bars_ret = ax.barh(
            y_labels,
            props["No"],
            height=0.58,
            color=c_retained,
            edgecolor=MOCHA["base"],
            linewidth=0.8,
            alpha=0.88,
            label="Retained",
        )
        bars_churn = ax.barh(
            y_labels,
            props["Yes"],
            left=props["No"],
            height=0.58,
            color=c_churned,
            edgecolor=MOCHA["base"],
            linewidth=0.8,
            alpha=0.88,
            label="Churned",
        )

        has_narrow_churn = any(0 < b.get_width() < 0.10 for b in bars_churn)

        for b_ret, b_ch, n in zip(bars_ret, bars_churn, totals):
            y_mid = b_ret.get_y() + b_ret.get_height() / 2
            w_ret = b_ret.get_width()
            w_ch = b_ch.get_width()

            # Retained % label
            if w_ret >= 0.10:
                ax.text(
                    w_ret / 2,
                    y_mid,
                    f"{w_ret * 100:.1f}%",
                    ha="center",
                    va="center",
                    color=MOCHA["base"],
                    fontsize=9.5,
                    fontweight="bold",
                )
            elif w_ret > 0:
                ax.text(
                    0.008,
                    y_mid,
                    f"{w_ret * 100:.1f}%",
                    ha="left",
                    va="center",
                    color=MOCHA["base"],
                    fontsize=8.5,
                    fontweight="bold",
                )

            # Churned % label + sample size
            if w_ch >= 0.10:
                ax.text(
                    w_ret + w_ch / 2,
                    y_mid,
                    f"{w_ch * 100:.1f}%",
                    ha="center",
                    va="center",
                    color=MOCHA["base"],
                    fontsize=9.5,
                    fontweight="bold",
                )
                ax.text(
                    1.015,
                    y_mid,
                    f"n = {n:,}",
                    ha="left",
                    va="center",
                    color=MOCHA["subtext0"],
                    fontsize=9.2,
                )
            elif w_ch > 0:
                ax.text(
                    1.015,
                    y_mid,
                    f"{w_ch * 100:.1f}%  (n = {n:,})",
                    ha="left",
                    va="center",
                    color=c_churned,
                    fontsize=9.2,
                    fontweight="semibold",
                )
            else:
                ax.text(
                    1.015,
                    y_mid,
                    f"0.0%  (n = {n:,})",
                    ha="left",
                    va="center",
                    color=MOCHA["subtext0"],
                    fontsize=9.2,
                )

        # Extra right headroom when a narrow churn label sits outside the bar
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)
        ax.set_xlim(0, 1.24 if has_narrow_churn else 1.13)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))

        ax.set_xlabel("Share of Customers")
        ax.set_title(f"Churn Rate by {label}", pad=36)
        ax.tick_params(axis="y", labelsize=10.2, colors=MOCHA["text"])

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=2,
            frameon=True,
            columnspacing=1.4,
            handletextpad=0.6,
        )

        return fig

    selected_col = churn_feature_dd.value
    selected_label = churn_feature_dd.selected_key
    plot_churn_crosstab(df, selected_col, selected_label)
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### EDA - Correlation using Phik
      """)
      ]
    )
    return


@app.cell
def _(df):
    # Prepare clean frame: drop unique ID, coerce TotalCharges, treat SeniorCitizen as categorical
    INTERVAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

    phik_df = df.drop(columns=["customerID"], errors="ignore").copy()
    phik_df["TotalCharges"] = pd.to_numeric(phik_df["TotalCharges"], errors="coerce")
    phik_df = phik_df.dropna(subset=INTERVAL_COLS + ["Churn"])

    # Compute core matrices once (njobs=-1 uses all CPU cores in phik 0.12.5)
    phik_corr = phik_df.phik_matrix(interval_cols=INTERVAL_COLS, njobs=-1)
    phik_sig = phik_df.significance_matrix(interval_cols=INTERVAL_COLS, njobs=-1)
    global_vals, global_cols = phik_df.global_phik(interval_cols=INTERVAL_COLS)
    global_series = pd.Series(global_vals.ravel(), index=global_cols).sort_values()
    return INTERVAL_COLS, global_series, phik_corr, phik_df, phik_sig


@app.cell
def _(
    INTERVAL_COLS,
    MOCHA,
    global_series,
    mocha_cmap,
    phik_corr,
    phik_df,
    phik_sig,
):
    # Diverging Mocha colormap centered at 0 for outlier residuals
    MOCHA_DIVERGING = LinearSegmentedColormap.from_list(
        "catppuccin_mocha_div",
        ["#89b4fa", "#313244", "#f38ba8"],  # Blue (less than expected) -> Surface0 -> Red (more than expected)
    )


    def plot_phik_heatmap(
        matrix: pd.DataFrame,
        title: str,
        cbar_label: str,
        *,
        vmin: float = 0.0,
        vmax: float | None = None,
        fmt: str = ".2f",
        upper_triangle: bool = True,
        cmap=None,
    ) -> plt.Figure:
        """Render a Catppuccin Mocha heatmap for phik correlation or significance matrices."""
        fig, ax = plt.subplots(figsize=(12.5, 9.5))

        mask = None
        if upper_triangle:
            mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)

        sns.heatmap(
            matrix,
            mask=mask,
            cmap=cmap or mocha_cmap,
            vmin=vmin,
            vmax=vmax,
            annot=True,
            fmt=fmt,
            annot_kws={"size": 7.8, "weight": "medium"},
            linewidths=0.6,
            linecolor=MOCHA["base"],
            square=True,
            cbar_kws={"label": cbar_label, "shrink": 0.72, "pad": 0.02},
            ax=ax,
        )

        ax.set_title(title, pad=16, fontsize=14)
        ax.tick_params(axis="x", rotation=40, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)
        ax.grid(False)

        # Style colorbar labels to match Mocha text tokens
        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.label.set_color(MOCHA["text"])
        cbar.ax.tick_params(colors=MOCHA["subtext0"], labelsize=8.8)
        cbar.outline.set_edgecolor(MOCHA["surface1"])

        return fig


    def plot_global_phik(series: pd.Series) -> plt.Figure:
        """Plot Global Phi_K per feature as a ranked horizontal bar chart."""
        fig, ax = plt.subplots(figsize=(10.5, 6.8))

        colors = [
            MOCHA["cycle"][3] if name == "Churn" else MOCHA["cycle"][0]
            for name in series.index
        ]
        bars = ax.barh(
            series.index,
            series.values,
            color=colors,
            edgecolor=MOCHA["base"],
            height=0.65,
            alpha=0.9,
        )

        for bar, val in zip(bars, series.values):
            ax.text(
                val + 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                va="center",
                ha="left",
                color=MOCHA["text"],
                fontsize=8.8,
                fontweight="bold",
            )

        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Global φₖ (Correlation with all other features combined)")
        ax.set_title("Global φₖ Feature Correlation (Churn highlighted)", pad=14)
        ax.tick_params(axis="y", labelsize=9.5, colors=MOCHA["text"])

        return fig


    def plot_outlier_significance(
        df_in: pd.DataFrame, col_x: str, col_y: str = "Churn"
    ) -> plt.Figure:
        """Plot normalized contingency residuals (Z-scores) for a pair of features."""
        sub_intervals = [c for c in INTERVAL_COLS if c in (col_x, col_y)]
        outlier_mat = df_in[[col_x, col_y]].outlier_significance_matrix(
            interval_cols=sub_intervals
        )

        vmax = max(abs(outlier_mat.to_numpy()).max(), 1.0)
        fig, ax = plt.subplots(figsize=(8.2, 4.8))

        sns.heatmap(
            outlier_mat,
            cmap=MOCHA_DIVERGING,
            center=0.0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt=".1f",
            annot_kws={"size": 10, "weight": "bold"},
            linewidths=0.8,
            linecolor=MOCHA["base"],
            cbar_kws={"label": "Outlier Significance (Z-score)", "shrink": 0.85},
            ax=ax,
        )

        ax.set_title(f"Outlier Significance: {col_x} vs. {col_y}", pad=14)
        ax.set_xlabel(col_y)
        ax.set_ylabel(col_x)
        ax.tick_params(axis="x", rotation=0, labelsize=10)
        ax.tick_params(axis="y", rotation=0, labelsize=10)
        ax.grid(False)

        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.label.set_color(MOCHA["text"])
        cbar.ax.tick_params(colors=MOCHA["subtext0"], labelsize=9)
        cbar.outline.set_edgecolor(MOCHA["surface1"])

        return fig


    # Render all four diagnostic views as tabs
    mo.ui.tabs({
        "φₖ Matrix": plot_phik_heatmap(
            phik_corr,
            title="Telco Churn — φₖ Correlation Matrix (Linear & Non-Linear)",
            cbar_label="φₖ Correlation (0 = none, 1 = perfect)",
            vmin=0.0,
            vmax=1.0,
        ),
        "Global φₖ": plot_global_phik(global_series),
        "Significance (Z)": plot_phik_heatmap(
            phik_sig,
            title="Statistical Significance Matrix (One-Sided Z-Score)",
            cbar_label="Significance (Z-score; > 3 ≈ strong)",
            vmin=0.0,
            vmax=min(float(np.nanmax(phik_sig.to_numpy())), 15.0),
            fmt=".1f",
        ),
        "Outliers (Contract vs Churn)": plot_outlier_significance(
            phik_df, "Contract", "Churn"
        ),
    })
    return


@app.cell
def _(MOCHA, df):
    def plot_customer_lifelines(
        df_in: pd.DataFrame,
        *,
        n: int = 40,
        duration_col: str = "tenure",
        event_col: str = "Churn",
        id_col: str | None = "customerID",
        random_state: int | None = 42,
        sort_by: str = "duration",  # "duration" or "status"
    ) -> plt.Figure:
        """Plot a random sample of customer lifelines (event vs. right-censored)."""
        c_retained = MOCHA["cycle"][2]  # "#a6e3a1" (Green - censored / still active)
        c_churned = MOCHA["cycle"][3]   # "#f38ba8" (Red - churn event observed)

        cols = [duration_col, event_col]
        use_ids = id_col is not None and id_col in df_in.columns
        if use_ids:
            cols.append(id_col)

        sample = df_in[cols].dropna().sample(n=min(n, len(df_in)), replace=False, random_state=random_state).copy()

        # Handle Churn stored as "Yes"/"No", bool, or 1/0
        # Handle Churn regardless of dtype (bool, int/float, object, string, or category)
        ev = sample[event_col]
        if pd.api.types.is_bool_dtype(ev):
            sample["_event"] = ev
        elif pd.api.types.is_numeric_dtype(ev):
            sample["_event"] = ev.astype(int) == 1
        else:
            sample["_event"] = (
                ev.astype(str).str.strip().str.lower().isin(["yes", "1", "true"])
            )

        sample = sample.reset_index(drop=True)
        y_pos = np.arange(len(sample))
        durations = sample[duration_col].to_numpy()
        events = sample["_event"].to_numpy()

        n_churn = int(events.sum())
        n_ret = len(sample) - n_churn

        # Scale figure height gracefully with sample size n
        fig_h = max(5.5, min(11.0, 1.8 + 0.17 * len(sample)))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        # Draw horizontal lifelines
        ret_mask = ~events
        if ret_mask.any():
            ax.hlines(
                y_pos[ret_mask],
                xmin=0,
                xmax=durations[ret_mask],
                color=c_retained,
                linewidth=2.0,
                alpha=0.85,
            )
            # Hollow circle denotes right-censored (still active at end of window)
            ax.scatter(
                durations[ret_mask],
                y_pos[ret_mask],
                marker="o",
                s=42,
                facecolors=MOCHA["base"],
                edgecolors=c_retained,
                linewidths=1.8,
                zorder=3,
                label=f"Retained / Censored (n = {n_ret})",
            )

        if events.any():
            ax.hlines(
                y_pos[events],
                xmin=0,
                xmax=durations[events],
                color=c_churned,
                linewidth=2.0,
                alpha=0.9,
            )
            # Filled circle denotes observed churn event
            ax.scatter(
                durations[events],
                y_pos[events],
                marker="o",
                s=42,
                facecolors=c_churned,
                edgecolors=MOCHA["base"],
                linewidths=0.6,
                zorder=3,
                label=f"Churned / Event (n = {n_churn})",
            )

        # Subtle vertical reference at the max observed tenure in the full dataset
        max_tenure = df_in[duration_col].max()
        ax.axvline(
            max_tenure,
            color=MOCHA["overlay0"],
            linestyle=":",
            linewidth=1.3,
            label=f"Max Tenure ({max_tenure:.0f} mos)",
        )

        # X-axis grid only (easier to read tenure length)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlim(0, max_tenure * 1.05)
        ax.set_ylim(-0.8, len(sample) - 0.2)
        ax.set_xlabel("Tenure (Months)")
        ax.set_ylabel("Customer Sample")

        # Show customer IDs when sample is small enough to stay legible
        if use_ids and len(sample) <= 45:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sample[id_col], fontsize=7.5, color=MOCHA["subtext0"])
        else:
            ax.set_yticks([])

        ax.set_title(
            f"Customer Lifelines — Random Sample (n = {len(sample)}, {n_churn / len(sample) * 100:.1f}% churned)",
            pad=36,
        )

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=3,
            frameon=True,
            columnspacing=1.3,
            handletextpad=0.5,
        )

        return fig


    plot_customer_lifelines(df, n=40, random_state=42, sort_by="status")
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Data Preparation
      """)
      ]
    )
    return


@app.cell
def _(df):
    df.set_index('customerID', inplace=True)
    return


@app.cell
def _(df):
    df.head()
    return


@app.cell
def _():
    return


@app.cell
def _(df):
    # map Churn {"No": 0, "yes": 1}

    df["Churn"] = df["Churn"].str.strip().map({"No": False, "Yes": True})
    return


@app.cell
def _(df):
    round(df["Churn"].value_counts(normalize=True)*100, 3)
    return


@app.cell
def _(df):
    # Convert "tenure" to float

    df["tenure"] = df["tenure"].astype(float)
    return


@app.cell
def _(df):
    # Replace the missing "TotalCharges" values with 0.0

    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Modeling
      """
      )
    ])
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      #### Survival Probability for the average customer

      First we will use the Kaplan-Meier non-parametric model to estimate the survival probability of an average customer,
      i.e. not for an individual customer
      """
      )
    ])
    return


@app.cell
def _(df):
    durations = df['tenure'].values
    churns = df['Churn'].values

    kmf = KaplanMeierFitter()
    kmf.fit(
      durations=durations,
      event_observed=churns,
      label="Estimate for the Average Customer",
    )

    time, survival_prob = kaplan_meier_estimator(churns, durations)
    return kmf, survival_prob, time


@app.cell
def _(MOCHA, kmf, survival_prob, time):
    def plot_km_survival(
        time: np.ndarray,
        survival_prob: np.ndarray,
        *,
        kmf=None,
        ref_prob: float | None = 0.70,
        title: str = "Kaplan–Meier Customer Survival Probability — All Customers",
    ) -> plt.Figure:
        """Plot a Catppuccin Mocha Kaplan–Meier survival step curve with CI and threshold marker."""
        c_curve = MOCHA["cycle"][0]  # "#89b4fa" (Blue - overall cohort)
        c_ref = MOCHA["cycle"][1]    # "#fab387" (Peach - reference threshold)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        # Optional 95% confidence interval band from lifelines' KaplanMeierFitter
        if kmf is not None and hasattr(kmf, "confidence_interval_"):
            ci = kmf.confidence_interval_
            ax.fill_between(
                ci.index,
                ci.iloc[:, 0],
                ci.iloc[:, 1],
                step="post",
                color=c_curve,
                alpha=0.18,
                linewidth=0,
                label="95% Confidence Interval",
            )

        # Main Kaplan-Meier step curve
        ax.step(
            time,
            survival_prob,
            where="post",
            color=c_curve,
            linewidth=2.4,
            label="Survival Probability Ŝ(t)",
            zorder=3,
        )

        # Reference threshold line + exact crossing marker
        if ref_prob is not None:
            cross_idx = np.where(survival_prob <= ref_prob)[0]
            if len(cross_idx) > 0:
                t_cross = float(time[cross_idx[0]])
                s_cross = float(survival_prob[cross_idx[0]])

                ax.hlines(
                    y=ref_prob,
                    xmin=0,
                    xmax=t_cross,
                    linestyles="--",
                    colors=c_ref,
                    linewidth=1.6,
                    label=f"{ref_prob * 100:.0f}% Survival ({t_cross:.0f} mos)",
                    zorder=2,
                )
                ax.vlines(
                    x=t_cross,
                    ymin=0,
                    ymax=s_cross,
                    linestyles=":",
                    colors=c_ref,
                    linewidth=1.4,
                    zorder=2,
                )
                ax.scatter(
                    [t_cross],
                    [s_cross],
                    color=c_ref,
                    edgecolors=MOCHA["base"],
                    linewidths=1.0,
                    s=52,
                    zorder=4,
                )
                ax.annotate(
                    f"{ref_prob * 100:.0f}% at {t_cross:.0f} mos",
                    xy=(t_cross, s_cross),
                    xytext=(t_cross + 2.0, s_cross + 0.04),
                    color=c_ref,
                    fontsize=9.5,
                    fontweight="bold",
                )
            else:
                # Curve never drops below ref_prob; draw subtle full-width line
                ax.hlines(
                    y=ref_prob,
                    xmin=0,
                    xmax=float(time.max()),
                    linestyles="--",
                    colors=c_ref,
                    linewidth=1.5,
                    label=f"{ref_prob * 100:.0f}% Survival Threshold",
                    zorder=2,
                )

        ax.set_xlim(0, float(time.max()) * 1.03)
        ax.set_ylim(0.0, 1.04)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        # Raw strings avoid Python 3.12+ SyntaxWarning on \hat
        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Estimated Survival Probability $\hat{S}(t)$")
        ax.set_title(title, pad=36)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=3,
            frameon=True,
            columnspacing=1.3,
            handletextpad=0.6,
        )

        return fig


    plot_km_survival(time, survival_prob, kmf=kmf, ref_prob=0.70)
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      As seen from the chart, the survival probability $\mathbf{S}{(t)}$ declines with tenure
      Customer retention efforts can be costly and a company will lose profitability
      if such measures are applied without discretion.
      Let's say we want to have our customer retention procedure only kick in
      when $\mathbf{S}{(t)}$ falls below 70%.

      From the chart it appears that this will have to happen when the tenure exceeds 51 months.

      This model represents the average customer which means customer retention
      will always happen when a customer’s tenure exceeds 51 months.
      """
      )
    ])
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      #### Survial Probability for the average customer - Split by categorical variables
      """)
      ]
    )
    return


@app.cell
def _(MOCHA, df):
    def _to_bool_event(series: pd.Series) -> np.ndarray:
        """Safely convert Churn series of any pandas dtype to a boolean numpy array."""
        if pd.api.types.is_bool_dtype(series):
            return series.to_numpy(dtype=bool)
        if pd.api.types.is_numeric_dtype(series):
            return (series.astype(int) == 1).to_numpy()
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .isin(["yes", "1", "true"])
            .to_numpy()
        )


    def plot_categorical_survival(
        df_in: pd.DataFrame,
        feature: str,
        *,
        duration_col: str = "tenure",
        event_col: str = "Churn",
        ref_prob: float | None = 0.70,
        show_ci: bool = True,
        title: str | None = None,
    ) -> plt.Figure:
        """Plot segmented Kaplan–Meier survival curves with dotted drop-lines at ref_prob."""
        plot_df = df_in[[feature, duration_col, event_col]].dropna().copy()
        plot_df["_event"] = _to_bool_event(plot_df[event_col])

        # Fit each segment once so we can sort legend highest-to-lowest survival
        segments = []
        for cat in plot_df[feature].unique():
            sub = plot_df.loc[plot_df[feature] == cat]
            durations = sub[duration_col].to_numpy()
            events = sub["_event"].to_numpy()
            time, surv_prob = kaplan_meier_estimator(events, durations)

            ci_df = None
            if show_ci and len(sub) >= 10:
                kmf_seg = KaplanMeierFitter().fit(durations=durations, event_observed=events)
                ci_df = kmf_seg.confidence_interval_

            t_cross, s_cross = None, None
            if ref_prob is not None:
                cross_idx = np.where(surv_prob <= ref_prob)[0]
                if len(cross_idx) > 0:
                    t_cross = float(time[cross_idx[0]])
                    s_cross = float(surv_prob[cross_idx[0]])

            segments.append({
                "cat": str(cat),
                "n": len(sub),
                "time": time,
                "surv": surv_prob,
                "end_surv": float(surv_prob[-1]),
                "ci": ci_df,
                "t_cross": t_cross,
                "s_cross": s_cross,
            })

        # Order segments from highest retention to lowest retention
        segments.sort(key=lambda s: s["end_surv"], reverse=True)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi
        palette = MOCHA["cycle"]

        max_time = 0.0
        cross_annotations = []

        for i, seg in enumerate(segments):
            color = palette[i % len(palette)]
            max_time = max(max_time, float(seg["time"].max()))

            if seg["ci"] is not None:
                ci = seg["ci"]
                ax.fill_between(
                    ci.index,
                    ci.iloc[:, 0],
                    ci.iloc[:, 1],
                    step="post",
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )

            # Show crossing month in legend if curve crosses ref_prob
            if ref_prob is not None and seg["t_cross"] is not None:
                leg_label = f"{seg['cat']}  (n={seg['n']:,} · {ref_prob*100:.0f}%: {seg['t_cross']:.0f}m)"
            else:
                leg_label = f"{seg['cat']}  (n={seg['n']:,})"

            ax.step(
                seg["time"],
                seg["surv"],
                where="post",
                color=color,
                linewidth=2.3,
                label=leg_label,
                zorder=3,
            )

            # Dotted vertical drop-line down to the x-axis + intersection marker
            if ref_prob is not None and seg["t_cross"] is not None:
                ax.vlines(
                    x=seg["t_cross"],
                    ymin=0,
                    ymax=seg["s_cross"],
                    linestyles=":",
                    colors=color,
                    linewidth=1.5,
                    alpha=0.88,
                    zorder=2,
                )
                ax.scatter(
                    [seg["t_cross"]],
                    [seg["s_cross"]],
                    color=color,
                    edgecolors=MOCHA["base"],
                    linewidths=0.9,
                    s=44,
                    zorder=4,
                )
                cross_annotations.append((seg["t_cross"], color))

        # Stagger bottom month labels slightly if two crossings sit close together
        if cross_annotations:
            cross_annotations.sort(key=lambda pair: pair[0])
            last_x = -999.0
            level = 0
            for t_x, color in cross_annotations:
                if t_x - last_x < 4.5:
                    level = (level + 1) % 2
                else:
                    level = 0
                y_text = 0.03 + level * 0.055
                ax.text(
                    t_x,
                    y_text,
                    f"{t_x:.0f}m",
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize=8.3,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.18",
                        facecolor=MOCHA["base"],
                        edgecolor="none",
                        alpha=0.85,
                    ),
                    zorder=5,
                )
                last_x = t_x

        # Subtle horizontal reference line
        if ref_prob is not None:
            ax.hlines(
                y=ref_prob,
                xmin=0,
                xmax=max_time,
                linestyles="--",
                colors=MOCHA["overlay0"],
                linewidth=1.4,
                zorder=2,
            )
            ax.text(
                max_time * 1.005,
                ref_prob,
                f"{ref_prob * 100:.0f}%",
                va="center",
                ha="left",
                color=MOCHA["subtext0"],
                fontsize=8.8,
                fontweight="semibold",
            )

        ax.set_xlim(0, max_time * 1.06)
        ax.set_ylim(0.0, 1.04)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Estimated Survival Probability $\hat{S}(t)$")

        n_cols = min(len(segments), 2)
        title_pad = 50 if len(segments) > 2 else 36
        ax.set_title(
            title or f"Kaplan–Meier Survival Curves by {feature}",
            pad=title_pad,
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=n_cols,
            frameon=True,
            columnspacing=1.5,
            handletextpad=0.6,
        )

        return fig


    SURV_FEATURES = {
        "Payment Method": "PaymentMethod",
        "Contract": "Contract",
        "Dependents": "Dependents",
        "Internet Service": "InternetService",
    }

    mo.ui.tabs({
        label: plot_categorical_survival(
            df,
            col,
            title=f"Customer Survival Probability by {label}",
        )
        for label, col in SURV_FEATURES.items()
    })
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Nelson-Aalen estimator
      The Nelson-Aalen estimator estimates the cumulative hazard rate.
      """)
      ]
    )
    return


@app.cell
def _(df):
    time_na, cum_hazard = nelson_aalen_estimator(
      event=df["Churn"].values,
      time=df["tenure"].values
    )
    return cum_hazard, time_na


@app.cell
def _(MOCHA, cum_hazard, time_na):
    def plot_nelson_aalen(
        time_na: np.ndarray,
        cum_hazard: np.ndarray,
        *,
        naf=None,
        ref_surv_prob: float | None = 0.70,
        ref_hazard: float | None = None,
        title: str = "Nelson–Aalen Cumulative Hazard — All Customers",
    ) -> plt.Figure:
        """Plot a Catppuccin Mocha Nelson–Aalen cumulative hazard step curve."""
        c_hazard = MOCHA["cycle"][3]  # "#f38ba8" (Red - accumulated churn risk)
        c_ref = MOCHA["cycle"][1]     # "#fab387" (Peach - reference threshold)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        # Optional 95% confidence band from lifelines' NelsonAalenFitter
        if naf is not None and hasattr(naf, "confidence_interval_"):
            ci = naf.confidence_interval_
            ax.fill_between(
                ci.index,
                ci.iloc[:, 0],
                ci.iloc[:, 1],
                step="post",
                color=c_hazard,
                alpha=0.18,
                linewidth=0,
                label="95% Confidence Interval",
            )

        # Main cumulative hazard step curve
        ax.step(
            time_na,
            cum_hazard,
            where="post",
            color=c_hazard,
            linewidth=2.4,
            label=r"Cumulative Hazard $\hat{H}(t)$",
            zorder=3,
        )

        # Determine reference hazard level (explicit value takes precedence over survival %)
        if ref_hazard is not None:
            h_ref = float(ref_hazard)
            ref_desc = f"H(t) = {h_ref:.2f} (≈ {np.exp(-h_ref) * 100:.0f}% survival)"
        elif ref_surv_prob is not None:
            h_ref = float(-np.log(ref_surv_prob))
            ref_desc = f"H(t) = {h_ref:.2f} ({ref_surv_prob * 100:.0f}% survival)"
        else:
            h_ref = None

        if h_ref is not None:
            cross_idx = np.where(cum_hazard >= h_ref)[0]
            if len(cross_idx) > 0:
                t_cross = float(time_na[cross_idx[0]])
                h_cross = float(cum_hazard[cross_idx[0]])

                ax.hlines(
                    y=h_ref,
                    xmin=0,
                    xmax=t_cross,
                    linestyles="--",
                    colors=c_ref,
                    linewidth=1.6,
                    label=f"{ref_desc} · {t_cross:.0f} mos",
                    zorder=2,
                )
                ax.vlines(
                    x=t_cross,
                    ymin=0,
                    ymax=h_cross,
                    linestyles=":",
                    colors=c_ref,
                    linewidth=1.5,
                    zorder=2,
                )
                ax.scatter(
                    [t_cross],
                    [h_cross],
                    color=c_ref,
                    edgecolors=MOCHA["base"],
                    linewidths=1.0,
                    s=52,
                    zorder=4,
                )
                ax.annotate(
                    f"{t_cross:.0f} mos",
                    xy=(t_cross, h_cross),
                    xytext=(t_cross + 1.8, h_cross - 0.045),
                    color=c_ref,
                    fontsize=9.5,
                    fontweight="semibold",
                )
            else:
                ax.hlines(
                    y=h_ref,
                    xmin=0,
                    xmax=float(time_na.max()),
                    linestyles="--",
                    colors=c_ref,
                    linewidth=1.5,
                    label=ref_desc,
                    zorder=2,
                )

        y_max = max(float(cum_hazard.max()), h_ref or 0.0)
        ax.set_xlim(0, float(time_na.max()) * 1.03)
        ax.set_ylim(0.0, y_max * 1.12)

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Estimated Cumulative Hazard $\hat{H}(t)$")
        ax.set_title(title, pad=36)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=3,
            frameon=True,
            columnspacing=1.3,
            handletextpad=0.6,
        )

        return fig


    # Equivalent to 70% survival (H ≈ 0.36); pass ref_hazard=0.70 for a literal 0.70 line
    plot_nelson_aalen(time_na, cum_hazard, ref_surv_prob=0.70)
    return


@app.cell
def _(MOCHA, df):
    def _to_bool_event(series: pd.Series) -> np.ndarray:
        """Safely convert Churn series of any pandas dtype to a boolean numpy array."""
        if pd.api.types.is_bool_dtype(series):
            return series.to_numpy(dtype=bool)
        if pd.api.types.is_numeric_dtype(series):
            return (series.astype(int) == 1).to_numpy()
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .isin(["yes", "1", "true"])
            .to_numpy()
        )


    def plot_categorical_nelson_aalen(
        df_in: pd.DataFrame,
        feature: str,
        *,
        duration_col: str = "tenure",
        event_col: str = "Churn",
        ref_surv_prob: float | None = 0.70,
        ref_hazard: float | None = None,
        show_ci: bool = True,
        title: str | None = None,
    ) -> plt.Figure:
        """Plot segmented Nelson–Aalen cumulative hazard curves with drop-lines."""
        plot_df = df_in[[feature, duration_col, event_col]].dropna().copy()
        plot_df["_event"] = _to_bool_event(plot_df[event_col])

        # Determine reference hazard threshold
        if ref_hazard is not None:
            h_ref = float(ref_hazard)
            ref_tag = f"H={h_ref:.2f}"
            ref_short = f"{np.exp(-h_ref) * 100:.0f}% surv."
        elif ref_surv_prob is not None:
            h_ref = float(-np.log(ref_surv_prob))
            ref_tag = f"H={h_ref:.2f} ({ref_surv_prob * 100:.0f}%)"
            ref_short = f"{ref_surv_prob * 100:.0f}%:"
        else:
            h_ref = None
            ref_tag = ""
            ref_short = ""

        segments = []
        for cat in plot_df[feature].unique():
            sub = plot_df.loc[plot_df[feature] == cat]
            durations = sub[duration_col].to_numpy()
            events = sub["_event"].to_numpy()
            time_na, cum_haz = nelson_aalen_estimator(event=events, time=durations)

            ci_df = None
            if show_ci and len(sub) >= 10:
                naf_seg = NelsonAalenFitter().fit(durations=durations, event_observed=events)
                ci_df = naf_seg.confidence_interval_

            t_cross, h_cross = None, None
            if h_ref is not None:
                cross_idx = np.where(cum_haz >= h_ref)[0]
                if len(cross_idx) > 0:
                    t_cross = float(time_na[cross_idx[0]])
                    h_cross = float(cum_haz[cross_idx[0]])

            segments.append({
                "cat": str(cat),
                "n": len(sub),
                "time": time_na,
                "haz": cum_haz,
                "end_haz": float(cum_haz[-1]),
                "ci": ci_df,
                "t_cross": t_cross,
                "h_cross": h_cross,
            })

        # Sort highest-risk (steepest final cumulative hazard) first so legend matches top-to-bottom curves
        segments.sort(key=lambda s: s["end_haz"], reverse=True)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi
        # Start with Red/Peach for highest risk, tapering toward Blue/Green for lowest risk
        risk_palette = [
            MOCHA["cycle"][3],  # Red
            MOCHA["cycle"][1],  # Peach
            MOCHA["cycle"][0],  # Blue
            MOCHA["cycle"][2],  # Green
            MOCHA["cycle"][4],  # Mauve
            MOCHA["cycle"][5],  # Teal
        ]

        max_time = 0.0
        max_haz = h_ref or 0.0
        cross_annotations = []

        for i, seg in enumerate(segments):
            color = risk_palette[i % len(risk_palette)]
            max_time = max(max_time, float(seg["time"].max()))
            max_haz = max(max_haz, float(seg["haz"].max()))

            if seg["ci"] is not None:
                ci = seg["ci"]
                ax.fill_between(
                    ci.index,
                    ci.iloc[:, 0],
                    ci.iloc[:, 1],
                    step="post",
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )

            if h_ref is not None and seg["t_cross"] is not None:
                leg_label = f"{seg['cat']}  (n={seg['n']:,} · {ref_short} {seg['t_cross']:.0f}m)"
            else:
                leg_label = f"{seg['cat']}  (n={seg['n']:,})"

            ax.step(
                seg["time"],
                seg["haz"],
                where="post",
                color=color,
                linewidth=2.3,
                label=leg_label,
                zorder=3,
            )

            # Dotted vertical drop-line down to x-axis + intersection marker
            if h_ref is not None and seg["t_cross"] is not None:
                ax.vlines(
                    x=seg["t_cross"],
                    ymin=0,
                    ymax=seg["h_cross"],
                    linestyles=":",
                    colors=color,
                    linewidth=1.5,
                    alpha=0.88,
                    zorder=2,
                )
                ax.scatter(
                    [seg["t_cross"]],
                    [seg["h_cross"]],
                    color=color,
                    edgecolors=MOCHA["base"],
                    linewidths=0.9,
                    s=44,
                    zorder=4,
                )
                cross_annotations.append((seg["t_cross"], color))

        y_top = max_haz * 1.12

        # Stagger bottom month tags proportionally so they never collide at any y-scale
        if cross_annotations:
            cross_annotations.sort(key=lambda pair: pair[0])
            last_x = -999.0
            level = 0
            for t_x, color in cross_annotations:
                if t_x - last_x < 4.5:
                    level = (level + 1) % 2
                else:
                    level = 0
                y_text = y_top * (0.028 + level * 0.055)
                ax.text(
                    t_x,
                    y_text,
                    f"{t_x:.0f}m",
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize=8.3,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.18",
                        facecolor=MOCHA["base"],
                        edgecolor="none",
                        alpha=0.85,
                    ),
                    zorder=5,
                )
                last_x = t_x

        # Subtle horizontal reference line with right-edge tag
        if h_ref is not None:
            ax.hlines(
                y=h_ref,
                xmin=0,
                xmax=max_time,
                linestyles="--",
                colors=MOCHA["overlay0"],
                linewidth=1.4,
                zorder=2,
            )
            ax.text(
                max_time * 1.008,
                h_ref,
                ref_tag,
                va="center",
                ha="left",
                color=MOCHA["subtext0"],
                fontsize=8.6,
                fontweight="bold",
            )

        ax.set_xlim(0, max_time * 1.11)
        ax.set_ylim(0.0, y_top)

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Estimated Cumulative Hazard $\hat{H}(t)$")

        n_cols = min(len(segments), 2)
        title_pad = 50 if len(segments) > 2 else 36
        ax.set_title(
            title or f"Nelson–Aalen Cumulative Hazard by {feature}",
            pad=title_pad,
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=n_cols,
            frameon=True,
            columnspacing=1.5,
            handletextpad=0.6,
        )

        return fig


    HAZARD_FEATURES = {
        "Payment Method": "PaymentMethod",
        "Contract": "Contract",
        "Dependents": "Dependents",
        "Internet Service": "InternetService",
    }

    mo.ui.tabs({
        label: plot_categorical_nelson_aalen(
            df,
            col,
            title=f"Nelson–Aalen Cumulative Hazard by {label}",
        )
        for label, col in HAZARD_FEATURES.items()
    })
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Survival Regression Model - By Customer

      So far, we have only looked at analyzing groups of customers.
      Now we are going to setup a model for an individual customer.
      This will increase the effectiveness of the customer retention mechanism
      and allow us to model the survival time as a function of the covariates (i.e. the customer features)


      """)
    ])
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Data Pre-processing
      """)
    ])
    return


@app.cell
def _(df):
    # Split the data
    X_df, y = get_x_y(data_frame=df, attr_labels=["Churn", "tenure"],
    pos_label=True)
    return X_df, y


@app.cell
def _(X_df):
    type(X_df)
    return


@app.cell
def _(X_df):
    X_df.head()
    return


@app.cell
def _(y):
    y[:5]
    return


@app.cell
def _(X_df, y):
    # Split data into train and test
    X_trn_df, X_tst_df, y_trn, y_tst = train_test_split(
      X_df,
      y,
      test_size=0.2,
      stratify=y["Churn"],
      shuffle=True,
      random_state=42,
    )
    return X_trn_df, X_tst_df, y_trn, y_tst


@app.cell
def _(y_trn, y_tst):
    # Convert y_trn and Y_tst to a pandas dataframe
    y_trn_df = pd.DataFrame(
      data={
        "tenure": [y_trn[i][1] for i in range(len(y_trn))],
        "Churn": [y_trn[i][0] for i in range(len(y_trn))]
      }
    )

    y_tst_df = pd.DataFrame(
      data={
        "tenure": [y_tst[i][1] for i in range(len(y_tst))],
        "Churn": [y_tst[i][0] for i in range(len(y_tst))]
      }
    )
    return y_trn_df, y_tst_df


@app.cell
def _(y_trn_df):
    mo.vstack(
      [
      y_trn_df.head(),
      print(y_trn_df.shape)
      ]
    )
    return


@app.cell
def _(y_trn_df, y_tst_df):
    print(f"Number of Training Samples: {len(y_trn_df):,}")

    print(f"\nNumber of Testing Samples: {len(y_tst_df):,}")
    return


@app.cell
def _(df):
    # Select numerical and categorical cols (excluding "tenure" and "Churn")

    exclusion_list = ["tenure", "Churn"]

    # Numerical cols
    nums = (
      df.drop(columns=exclusion_list, errors="ignore")
      .select_dtypes(include="number")
      .columns.tolist()
    )

    # Categorical cols
    cats = (
      df.drop(columns=exclusion_list, errors="ignore")
      .select_dtypes(include=["object", "string", "category"])
      .columns.tolist()
    )
    return cats, nums


@app.cell
def _(nums):
    # Modify nums by removing "SeniorCitizen"

    nums.remove("SeniorCitizen")

    print(nums)
    return


@app.cell
def _(cats):
    # Add "SeniorCitizen" to cats

    cats.insert(1, "SeniorCitizen")

    print(cats)
    return


@app.cell
def _(cats, nums):
    preprocessor = ColumnTransformer(
      transformers=[
        ('one-hot', OneHotEncoder(drop="first", sparse_output=False), cats),
        ('std-sca', StandardScaler(), nums)
      ],
      remainder="passthrough",
      verbose_feature_names_out=False
    ).set_output(transform="pandas")
    return (preprocessor,)


@app.cell
def _(X_trn_df, X_tst_df, preprocessor):
    X_trn_prp = preprocessor.fit_transform(X_trn_df)

    X_tst_prp = preprocessor.transform(X_tst_df)
    return X_trn_prp, X_tst_prp


@app.cell
def _(X_trn_prp):
    X_trn_prp.head()
    return


@app.cell
def _(X_trn_prp):
    print(X_trn_prp.shape)
    return


@app.cell
def _(X_tst_prp):
    X_tst_prp.head()
    return


@app.cell
def _(X_tst_prp):
    print(X_tst_prp.shape)
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Cox Proportional Hazards Regression
      """)
      ]
    )
    return


@app.cell
def _(X_trn_prp, y_trn):
    cph = CoxPHSurvivalAnalysis(alpha=0.1)
    cph.fit(X_trn_prp, y_trn)
    return (cph,)


@app.cell
def _(X_tst_prp, cph, y_tst_df):
    ci_cph = concordance_index_censored(y_tst_df["Churn"], y_tst_df["tenure"], cph.predict(X_tst_prp))

    print(f"The c-index of Cox PH is: {ci_cph[0]:.3f}")
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Plot survival curved for a few customers
      """)
    ])
    return


@app.cell
def _(X_tst_prp):
    X_tst_prp.head(1)
    return


@app.cell
def _(X_tst_prp, cph):
    # Predict survival curves once so dragging the slider is instant
    S_cph = cph.predict_survival_function(X_tst_prp)

    n_curves_slider = mo.ui.slider(
        start=1,
        stop=min(len(S_cph), 100),
        step=1,
        value=min(20, len(S_cph)),
        label="Number of customer curves:",
        show_value=True,
    )

    n_curves_slider
    return S_cph, n_curves_slider


@app.cell
def _(MOCHA, S_cph, n_curves_slider):
    # Smooth Catppuccin Mocha risk ramp: low survival (high risk) -> high survival (low risk)
    MOCHA_RISK_CMAP = LinearSegmentedColormap.from_list(
        "catppuccin_mocha_risk",
        ["#f38ba8", "#fab387", "#f9e2af", "#a6e3a1"],  # Red -> Peach -> Yellow -> Green
    )


    def plot_cph_survival_curves(
        surv_funcs,
        n_curves: int = 20,
        *,
        show_mean: bool = True,
        ref_prob: float | None = 0.70,
        title: str | None = None,
    ) -> plt.Figure:
        """Plot individual sksurv predicted survival curves colored by final survival probability."""
        subset = surv_funcs[:n_curves]
        end_probs = np.array([float(fn.y[-1]) for fn in subset])

        # Auto-tune alpha & linewidth so 5 curves look crisp and 50 don't turn muddy
        alpha = float(np.clip(0.90 - 0.011 * n_curves, 0.30, 0.88))
        lw = float(np.clip(2.2 - 0.02 * n_curves, 1.1, 2.2))

        norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        # Plot lowest-risk first so high-risk curves stay clearly visible on top
        draw_order = np.argsort(end_probs)[::-1]
        for idx in draw_order:
            curve = subset[idx]
            ax.step(
                curve.x,
                curve.y,
                where="post",
                color=MOCHA_RISK_CMAP(norm(end_probs[idx])),
                alpha=alpha,
                linewidth=lw,
                zorder=2,
            )

        # Overlay mean survival curve across the displayed sample
        if show_mean and len(subset) > 1:
            common_x = subset[0].x
            mean_y = np.mean([fn(common_x) for fn in subset], axis=0)
            ax.step(
                common_x,
                mean_y,
                where="post",
                color=MOCHA["text"],  # "#cdd6f4" crisp contrast on dark canvas
                linewidth=2.6,
                linestyle="--",
                label=f"Mean of {n_curves} curves",
                zorder=4,
            )

        # Subtle horizontal reference line
        max_x = float(max(fn.x[-1] for fn in subset))
        if ref_prob is not None:
            ax.hlines(
                y=ref_prob,
                xmin=0,
                xmax=max_x,
                linestyles=":",
                colors=MOCHA["overlay0"],
                linewidth=1.3,
                zorder=1,
            )
            ax.text(
                max_x * 1.008,
                ref_prob,
                f"{ref_prob * 100:.0f}%",
                va="center",
                ha="left",
                color=MOCHA["subtext0"],
                fontsize=8.6,
                fontweight="bold",
            )

        # Colorbar encodes predicted end-of-window survival probability
        sm = mpl.cm.ScalarMappable(cmap=MOCHA_RISK_CMAP, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.045, shrink=0.88)
        cbar.set_label(f"Predicted Survival at {max_x:.0f} mos", color=MOCHA["text"], fontsize=9.8)
        cbar.ax.tick_params(colors=MOCHA["subtext0"], labelsize=8.8)
        cbar.outline.set_edgecolor(MOCHA["surface1"])

        ax.set_xlim(0, max_x * 1.055)
        ax.set_ylim(0.0, 1.04)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Predicted Survival Probability $\hat{S}(t \mid x)$")
        ax.set_title(
            title or f"CoxPH Predicted Survival Curves (First {n_curves} Test Customers)",
            pad=32 if show_mean and len(subset) > 1 else 14,
        )

        if show_mean and len(subset) > 1:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.02),
                frameon=True,
            )

        return fig


    plot_cph_survival_curves(S_cph, n_curves=n_curves_slider.value)
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Feature Selection: Which Variable is Most Predictive

      The model above considered all available variables for prediction
      Next, we want to investigate which single variable is the best risk predictor. Therefore, we fit a Cox model to each variable individually
      and record the c-index on the training set.
      """)
      ]
    )
    return


@app.cell
def _(cats, nums):
    # Define preprocessor
    preprocessor_fs = ColumnTransformer(
      transformers=[
        ("one-hot", OneHotEncoder(
          drop="first",
          sparse_output=False,
          handle_unknown="ignore"
        ), cats),
        ("std-sca", StandardScaler(), nums)
      ],
      remainder="passthrough",
      verbose_feature_names_out=False
    ).set_output(transform="pandas")
    return (preprocessor_fs,)


@app.cell
def _(X_trn_df, y_trn_df):
    # Generate cross-validation splits
    skf = StratifiedKFold(
      n_splits=5,
      shuffle=True,
      random_state=42
    )

    cv_splits = list(skf.split(X_trn_df, y_trn_df["Churn"]))
    return (cv_splits,)


@app.function
def cindex_scorer(estimator, X, y):
  return estimator.score(X, y)


@app.cell
def _(cv_splits):
    # instantiate rfecv
    rfecv_selector = RFECV(
      estimator=CoxPHSurvivalAnalysis(alpha=0.1),
      step=1,
      cv=cv_splits,
      min_features_to_select=1,
      scoring=cindex_scorer,
      n_jobs=-1
    )
    return (rfecv_selector,)


@app.cell
def _(preprocessor_fs, rfecv_selector):
    # build the pipeline
    pipe = Pipeline(steps=[
      ("preprocessor", preprocessor_fs),
      ("select", rfecv_selector),
      ("model", CoxPHSurvivalAnalysis(alpha=0.1))
    ])
    return (pipe,)


@app.cell
def _(pipe):
    pipe
    return


@app.cell
def _(X_trn_df, X_tst_df, pipe, y_trn, y_tst):
    # Fit and evaluate the pipeline
    pipe.fit(X_trn_df, y_trn)

    test_cindex = pipe.score(X_tst_df, y_tst)

    print(f"Test C-index: {test_cindex:.4f}")
    return


@app.cell
def _(pipe):
    selected_features = pipe.named_steps["select"].get_feature_names_out()

    print(selected_features)
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Random Survival Forests

      Optuna Hyperparameter Optimization
      """)
    ])
    return


@app.cell
def _(X_trn_df, cv_splits, preprocessor_fs, y_trn):
    def objective_rsf(trial):

        min_samples_leaf = trial.suggest_int(
            "min_samples_leaf", 1, 15
        )

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 200, 600, step=100
            ),

            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 5, 10, 15, 20, 30]
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                2 * min_samples_leaf,
                40
            ),

            "min_samples_leaf": min_samples_leaf,

            "max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]
            ),

            "max_samples": trial.suggest_float(
                "max_samples", 0.6, 1.0
            ),
        }

        rsf = RandomSurvivalForest(
            **params,
            bootstrap=True,
            n_jobs=-1,
            random_state=42,
            verbose=0
        )

        pipe = Pipeline([
            ("preprocessor", clone(preprocessor_fs)),
            ("model", rsf)
        ])

        scores = cross_val_score(
            estimator=pipe,
            X=X_trn_df,
            y=y_trn,
            cv=cv_splits,
            scoring=cindex_scorer,
            n_jobs=1,
            error_score="raise"
        )

        return np.mean(scores)

    return (objective_rsf,)


@app.cell
def _():
    # UI Trigger

    run_optuna_rsf = mo.ui.run_button(label="Run 40 Optuna Trials")

    run_optuna_rsf
    return (run_optuna_rsf,)


@app.cell
def _(objective_rsf, run_optuna_rsf):
    # Hide optuna logs
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Execution and Persistence
    storage_rsf = "sqlite:///pipeline_tuning.db"
    study_rsf = "random_survial_forests"

    # sampler
    sampler_rsf = optuna.samplers.TPESampler(seed=42)

    # Load or create study
    study_rsf = optuna.create_study(
      study_name = study_rsf,
      storage=storage_rsf,
      direction="maximize",
      sampler=sampler_rsf,
      load_if_exists=True,
    )

    if run_optuna_rsf.value:
      study_rsf.optimize(objective_rsf, n_trials=40, show_progress_bar=True)

    mo.md(f"**Completed Trials: {len(study_rsf.trials)} | Best CV C-index: {study_rsf.best_value:.4f}")
    return (study_rsf,)


@app.cell
def _(study_rsf):
    study_rsf.best_params
    return


@app.cell
def _(study_rsf):
    # Reload the persisted study from disk

    loaded_study = optuna.load_study(
      study_name="random_survial_forests",
      storage="sqlite:///pipeline_tuning.db",
    )

    # Stop execution if no trials exist in the SQLite DB yet
    mo.stop(len(study_rsf.trials) == 0, mo.md("Click **Run 40 Optuna Trials** above to generate plots."))

    history_plot = mo.ui.plotly(plot_optimization_history(loaded_study))
    importance_plot = mo.ui.plotly(plot_param_importances(loaded_study))
    slice_plot = mo.ui.plotly(plot_slice(loaded_study))

    mo.vstack([
      mo.hstack([history_plot, importance_plot], widths="equal"),
      slice_plot
    ])
    return


@app.cell
def _(X_trn_df, preprocessor_fs, study_rsf, y_trn):
    # Fit the model with the best parameters

    best_rsf = RandomSurvivalForest(
      **study_rsf.best_params,
      bootstrap=True,
      n_jobs=1,
      random_state=42,
      verbose=0
    )

    best_pipe = Pipeline(steps=[
      ("preprocessor", clone(preprocessor_fs)),
      ("model", best_rsf)
    ])

    best_pipe.fit(X_trn_df, y_trn)

    print("Random Survival Forest fitted successfully")
    return (best_pipe,)


@app.cell
def _(X_tst_df, best_pipe, y_tst):
    test_cindex_rsf = best_pipe.score(
      X_tst_df,
      y_tst
    )

    print(f"Test C-index: {test_cindex_rsf:.4f}")
    return


@app.cell
def _(X_tst_df, best_pipe, y_tst):
    result_rsf = permutation_importance(
      best_pipe,
      X_tst_df,
      y_tst,
      n_repeats=10,
      random_state=42,
      n_jobs=1
    )
    return (result_rsf,)


@app.cell
def _(MOCHA, X_tst_df, result_rsf):
    def build_perm_importance_df(result, feature_names) -> pd.DataFrame:
        """Build a sorted summary DataFrame from sklearn permutation_importance output."""
        raw = result.importances  # shape: (n_features, n_repeats)
        df_perm = pd.DataFrame({
            "Feature": list(feature_names),
            "Mean": result.importances_mean,
            "Std": result.importances_std,
            "Median": np.median(raw, axis=1),
            "Min": raw.min(axis=1),
            "Max": raw.max(axis=1),
        })
        return df_perm.sort_values("Mean", ascending=False).reset_index(drop=True)


    def plot_perm_bar(
        perm_df: pd.DataFrame,
        *,
        top_n: int = 20,
        metric_label: str = "Importance (Score Drop when Permuted)",
    ) -> plt.Figure:
        """Plot horizontal bar chart of mean permutation importance ± 1 std."""
        plot_df = perm_df.head(top_n).iloc[::-1].copy()  # highest importance on top

        c_pos = MOCHA["cycle"][0]  # "#89b4fa" (Blue - helpful feature)
        c_neg = MOCHA["cycle"][3]  # "#f38ba8" (Red - negative / noisy feature)
        colors = [c_pos if v >= 0 else c_neg for v in plot_df["Mean"]]

        fig_h = max(4.2, 1.3 + 0.36 * len(plot_df))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        y_pos = np.arange(len(plot_df))
        ax.barh(
            y_pos,
            plot_df["Mean"],
            xerr=plot_df["Std"],
            height=0.62,
            color=colors,
            edgecolor=MOCHA["base"],
            linewidth=0.7,
            alpha=0.88,
            error_kw={
                "ecolor": MOCHA["subtext0"],
                "elinewidth": 1.3,
                "capsize": 3,
                "capthick": 1.2,
            },
            zorder=3,
        )

        # Zero reference line
        ax.axvline(0.0, color=MOCHA["overlay0"], linestyle="--", linewidth=1.2, zorder=2)

        # Direct numeric labels placed just past each bar + error bar
        max_span = max(
            float((plot_df["Mean"].abs() + plot_df["Std"]).max()),
            1e-4,
        )
        pad = max_span * 0.025
        for y, mean_v, std_v in zip(y_pos, plot_df["Mean"], plot_df["Std"]):
            if mean_v >= 0:
                ax.text(
                    mean_v + std_v + pad,
                    y,
                    f"{mean_v:+.4f}",
                    va="center",
                    ha="left",
                    color=MOCHA["text"],
                    fontsize=8.3,
                    fontweight="bold",
                )
            else:
                ax.text(
                    mean_v - std_v - pad,
                    y,
                    f"{mean_v:+.4f}",
                    va="center",
                    ha="right",
                    color=c_neg,
                    fontsize=8.3,
                    fontweight="bold",
                )

        # Dynamic x-limits so direct labels never clip
        x_min = min(float((plot_df["Mean"] - plot_df["Std"]).min()), 0.0)
        x_max = max(float((plot_df["Mean"] + plot_df["Std"]).max()), 0.0)
        span = max(x_max - x_min, 1e-4)
        ax.set_xlim(
            x_min - (span * 0.16 if x_min < 0 else span * 0.04),
            x_max + span * 0.16,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_df["Feature"], fontsize=9.2, color=MOCHA["text"])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlabel(metric_label)
        ax.set_title(
            f"Permutation Importance — Top {len(plot_df)} Features (Mean ± 1 Std, n_repeats={int(plot_df['Std'].notna().sum() > 0) and 10})",
            pad=14,
        )

        return fig


    def plot_perm_boxplot(
        result,
        feature_names,
        perm_df: pd.DataFrame,
        *,
        top_n: int = 20,
        metric_label: str = "Importance (Score Drop per Repeat)",
    ) -> plt.Figure:
        """Plot horizontal boxplots + individual repeat dots for permutation importance."""
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        top_features = list(perm_df.head(top_n)["Feature"])[::-1]  # highest on top
        data = [result.importances[name_to_idx[f]] for f in top_features]

        fig_h = max(4.2, 1.3 + 0.36 * len(top_features))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        bp = ax.boxplot(
            data,
            vert=False,
            patch_artist=True,
            showfliers=False,
            widths=0.56,
            medianprops={"color": MOCHA["text"], "linewidth": 1.8},
            whiskerprops={"color": MOCHA["subtext0"], "linewidth": 1.1},
            capprops={"color": MOCHA["subtext0"], "linewidth": 1.1},
        )

        rng = np.random.default_rng(42)
        c_pos = MOCHA["cycle"][0]  # Blue
        c_neg = MOCHA["cycle"][3]  # Red

        for i, (box, vals) in enumerate(zip(bp["boxes"], data), start=1):
            med = float(np.median(vals))
            color = c_pos if med >= 0 else c_neg
            box.set_facecolor(color)
            box.set_alpha(0.32)
            box.set_edgecolor(color)
            box.set_linewidth(1.2)

            # Overlay each individual repeat run with subtle vertical jitter
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                vals,
                np.full_like(vals, i, dtype=float) + jitter,
                color=color,
                edgecolors=MOCHA["base"],
                linewidths=0.4,
                s=22,
                alpha=0.82,
                zorder=4,
            )

        ax.axvline(0.0, color=MOCHA["overlay0"], linestyle="--", linewidth=1.2, zorder=2)

        ax.set_yticks(np.arange(1, len(top_features) + 1))
        ax.set_yticklabels(top_features, fontsize=9.2, color=MOCHA["text"])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlabel(metric_label)
        ax.set_title(
            f"Permutation Importance Distribution — Top {len(top_features)} Features",
            pad=14,
        )

        return fig


    # Build summary & render all three views in tabs
    perm_df = build_perm_importance_df(result_rsf, X_tst_df.columns)
    n_repeats = result_rsf.importances.shape[1]

    perm_bar_fig = plot_perm_bar(perm_df, top_n=20)
    perm_bar_fig.axes[0].set_title(
        f"Permutation Importance — Top {min(20, len(perm_df))} Features (Mean ± 1 Std, n_repeats={n_repeats})",
        pad=14,
    )

    mo.ui.tabs({
        "Bar Chart (Mean ± Std)": perm_bar_fig,
        "Distribution (Boxplot)": plot_perm_boxplot(
            result_rsf, X_tst_df.columns, perm_df, top_n=20
        ),
        "Summary Table": mo.ui.table(
            perm_df.assign(
                **{
                    c: perm_df[c].round(5)
                    for c in ["Mean", "Std", "Median", "Min", "Max"]
                }
            ),
            selection=None,
        ),
    })
    return build_perm_importance_df, perm_df, plot_perm_bar, plot_perm_boxplot


@app.cell
def _(X_tst_df, best_pipe, preprocessor):
    # Retrieve fitted components
    preprocessor_rsf = best_pipe.named_steps["preprocessor"]
    rsf = best_pipe.named_steps["model"]

    # Transform test data using the fitted preprocessor
    X_tst_prp_rsf = preprocessor.transform(X_tst_df)
    return X_tst_prp_rsf, rsf


@app.cell
def _(X_tst_df, X_tst_prp_rsf, rsf):
    # Calculate predicted risk scores
    risk_scores_rsf = rsf.predict(X_tst_prp_rsf)

    # Select customers across the risk distribution
    n_customers_rsf = min(7, len(X_tst_df))

    risk_order_rsf = np.argsort(risk_scores_rsf)

    selected_positions_rsf = risk_order_rsf[
        np.linspace(
            0,
            len(risk_order_rsf) - 1,
            n_customers_rsf
        ).round().astype(int)
    ]

    # Selected customer data
    X_samples_prp_rsf = X_tst_prp_rsf.iloc[selected_positions_rsf]

    sample_summary_rsf = pd.DataFrame({
        "customer_index": X_tst_df.index[selected_positions_rsf],
        "predicted_risk": risk_scores_rsf[selected_positions_rsf]
    })

    round(sample_summary_rsf, 3)
    return X_samples_prp_rsf, n_customers_rsf, sample_summary_rsf


@app.cell
def _(X_samples_prp_rsf, rsf):
    # Predict survival probabilities
    survival_probs_rsf = rsf.predict_survival_function(
        X_samples_prp_rsf,
        return_array=True
    )

    # Corresponding time points
    time_points_rsf = rsf.unique_times_

    print("Survival probability array:", survival_probs_rsf.shape)
    print("Number of time points:", len(time_points_rsf))
    return survival_probs_rsf, time_points_rsf


@app.cell
def _(
    MOCHA,
    n_customers_rsf,
    sample_summary_rsf,
    survival_probs_rsf,
    time_points_rsf,
):
    # Prepend (t=0, S=1.0) so curves anchor cleanly at the origin
    if time_points_rsf[0] > 0:
        plot_times_rsf = np.insert(time_points_rsf, 0, 0.0)
        plot_survival_rsf = np.column_stack([
            np.ones(len(survival_probs_rsf)),
            survival_probs_rsf,
        ])
    else:
        plot_times_rsf = time_points_rsf
        plot_survival_rsf = survival_probs_rsf

    # Build ordered risk-spectrum colors (low risk Green -> high risk Red)
    _rsf_cmap = LinearSegmentedColormap.from_list(
        "mocha_rsf_risk",
        ["#a6e3a1", "#94e2d5", "#89b4fa", "#f9e2af", "#fab387", "#f38ba8"],
    )
    rsf_colors = [
        _rsf_cmap(v)
        for v in np.linspace(0.0, 1.0, max(n_customers_rsf, 1))
    ]

    sample_labels_rsf = [
        f"Customer {idx}  (risk={risk:.2f})"
        for idx, risk in zip(
            sample_summary_rsf["customer_index"],
            sample_summary_rsf["predicted_risk"],
        )
    ]


    def plot_rsf_combined(
        times: np.ndarray,
        surv_mat: np.ndarray,
        labels: list[str],
        colors: list,
        *,
        ref_prob: float | None = 0.50,
    ) -> plt.Figure:
        """Plot all sampled RSF customer survival curves colored by risk rank."""
        fig, ax = plt.subplots(figsize=(11.2, 5.8))

        for i, label in enumerate(labels):
            ax.step(
                times,
                surv_mat[i],
                where="post",
                color=colors[i],
                linewidth=2.3,
                alpha=0.92,
                label=label,
                zorder=3,
            )

        max_x = float(times[-1])
        if ref_prob is not None:
            ax.hlines(
                y=ref_prob,
                xmin=0,
                xmax=max_x,
                linestyles="--",
                colors=MOCHA["overlay0"],
                linewidth=1.3,
                zorder=1,
            )
            ax.text(
                max_x * 1.008,
                ref_prob,
                f"{ref_prob * 100:.0f}%",
                va="center",
                ha="left",
                color=MOCHA["subtext0"],
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_xlim(0, max_x * 1.06)
        ax.set_ylim(0.0, 1.04)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Predicted Survival Probability $\hat{S}(t \mid x)$")
        ax.set_title("Random Survival Forest — Customer Survival Curves Across Risk Spectrum", pad=16)

        # Sidebar legend stays completely clear of all 7 curves
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            title="Low → High Risk",
            title_fontsize=9.2,
            fontsize=8.9,
            frameon=True,
        )

        return fig


    plot_rsf_combined(
        plot_times_rsf,
        plot_survival_rsf,
        sample_labels_rsf,
        rsf_colors,
        ref_prob=0.50,
    )
    return plot_survival_rsf, plot_times_rsf, rsf_colors, sample_labels_rsf


@app.cell
def _(MOCHA, plot_survival_rsf, plot_times_rsf, rsf_colors, sample_labels_rsf):
    def plot_rsf_individual_grid(
        times: np.ndarray,
        surv_mat: np.ndarray,
        labels: list[str],
        colors: list,
        *,
        n_cols: int = 3,
        ref_prob: float | None = 0.50,
    ) -> plt.Figure:
        """Plot each sampled RSF customer curve individually against ghosted cohort curves."""
        n = len(labels)
        n_rows = math.ceil(n / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12.2, 3.6 * n_rows),
            sharex=True,
            sharey=True,
        )
        axes_flat = np.atleast_1d(axes).ravel()
        max_x = float(times[-1])

        for i in range(n):
            ax = axes_flat[i]
            color = colors[i]

            # Ghost the other sampled customers softly for instant cohort context
            for j in range(n):
                if j != i:
                    ax.step(
                        times,
                        surv_mat[j],
                        where="post",
                        color=MOCHA["surface1"],
                        linewidth=1.0,
                        alpha=0.55,
                        zorder=1,
                    )

            # Soft fill + bold curve for the highlighted customer
            ax.fill_between(
                times,
                0,
                surv_mat[i],
                step="post",
                color=color,
                alpha=0.11,
                linewidth=0,
                zorder=2,
            )
            ax.step(
                times,
                surv_mat[i],
                where="post",
                color=color,
                linewidth=2.3,
                zorder=3,
            )

            # Optional 50% median survival threshold line + crossing dot
            if ref_prob is not None:
                ax.axhline(ref_prob, color=MOCHA["overlay0"], linestyle=":", linewidth=1.1, zorder=1)
                cross_idx = np.where(surv_mat[i] <= ref_prob)[0]
                if len(cross_idx) > 0:
                    tx = float(times[cross_idx[0]])
                    sy = float(surv_mat[i][cross_idx[0]])
                    ax.scatter([tx], [sy], color=color, edgecolors=MOCHA["base"], s=34, zorder=4)
                    ax.vlines(tx, 0, sy, linestyles=":", colors=color, linewidth=1.2, alpha=0.85)

            # End-of-window survival readout inside top-right corner
            end_s = float(surv_mat[i, -1]) * 100
            ax.text(
                0.97,
                0.93,
                f"S({max_x:.0f}m) = {end_s:.0f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=color,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor=MOCHA["mantle"],
                    edgecolor=MOCHA["surface1"],
                    alpha=0.9,
                ),
            )

            ax.set_title(labels[i], fontsize=10.2, fontweight="bold", color=MOCHA["text"], pad=8)
            ax.set_xlim(0, max_x * 1.03)
            ax.set_ylim(0.0, 1.04)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

            # Label outer axes only to avoid visual clutter
            row_idx, col_idx = divmod(i, n_cols)
            if col_idx == 0:
                ax.set_ylabel(r"$\hat{S}(t \mid x)$", fontsize=9.8)
            if row_idx == n_rows - 1 or i >= n - n_cols:
                ax.set_xlabel("Tenure (Months)", fontsize=9.5)

        # Hide any unused grid slots
        for ax in axes_flat[n:]:
            ax.set_visible(False)

        fig.suptitle(
            "Individual Customer Survival Curves (with Cohort Context)",
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.02,
            ha="left",
        )

        return fig


    plot_rsf_individual_grid(
        plot_times_rsf,
        plot_survival_rsf,
        sample_labels_rsf,
        rsf_colors,
        n_cols=3,
        ref_prob=0.50,
    )
    return


@app.cell
def _(sample_summary_rsf, survival_probs_rsf, time_points_rsf):
    survival_df_rsf = pd.DataFrame(
        survival_probs_rsf.T,
        index=time_points_rsf,
        columns=[
            f"Customer_{idx}"
            for idx in sample_summary_rsf["customer_index"]
        ]
    )

    survival_df_rsf.index.name = "tenure"

    round(survival_df_rsf.head(10), 3)
    return (survival_df_rsf,)


@app.cell
def _(survival_df_rsf):
    # Survival probabilities at selected tenures
    selected_tenures_rsf = [6, 12, 18, 24, 36, 48]

    survival_at_tenure_rsf = (
        survival_df_rsf
        .reindex(selected_tenures_rsf, method="nearest")
    )

    round(survival_at_tenure_rsf, 3)
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Gradient Boosting Survival Analysis with Optuna
      """)
      ]
    )
    return


@app.cell
def _(X_trn_df, cv_splits, preprocessor_fs, y_trn):
    def objective_gbs(trial):

        min_samples_leaf = trial.suggest_int(
            "min_samples_leaf", 1, 10
        )

        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),

            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 600, step=100
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 1, 5
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                2 * min_samples_leaf,
                40
            ),

            "min_samples_leaf": min_samples_leaf,

            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),

            "max_features": trial.suggest_categorical(
                "max_features",
                [None, "sqrt", "log2", 0.5, 0.75]
            ),

            "dropout_rate": trial.suggest_float(
                "dropout_rate", 0.0, 0.3
            )
        }

        gbc = GradientBoostingSurvivalAnalysis(
            loss="coxph",
            **params,
            random_state=42,
            verbose=0,
            n_iter_no_change=None
        )

        pipe = Pipeline([
            ("preprocessor", clone(preprocessor_fs)),
            ("model", gbc)
        ])

        scores = cross_val_score(
            estimator=pipe,
            X=X_trn_df,
            y=y_trn,
            cv=cv_splits,
            scoring=cindex_scorer,
            n_jobs=1,
            error_score="raise"
        )

        return float(np.mean(scores))

    return (objective_gbs,)


@app.cell
def _():
    # UI Trigger

    run_optuna_gbs = mo.ui.run_button(
        label="Run 40 Optuna Trials"
    )

    run_optuna_gbs
    return (run_optuna_gbs,)


@app.cell
def _(objective_gbs, run_optuna_gbs):
    # Hide optuna logs
    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    # Execution and Persistence
    storage_url_gbs = "sqlite:///pipeline_tuning.db"

    study_name_gbs = "gradient_boosting_survival_analysis"

    # Sampler
    sampler_gbs = optuna.samplers.TPESampler(seed=42)

    # Load or create study
    study_gbs = optuna.create_study(
        study_name=study_name_gbs,
        storage=storage_url_gbs,
        direction="maximize",
        sampler=sampler_gbs,
        load_if_exists=True,
    )

    if run_optuna_gbs.value:
        study_gbs.optimize(
            objective_gbs,
            n_trials=40,
            show_progress_bar=True
        )

    # Display results
    completed_trials_gbs = study_gbs.get_trials(
        states=(optuna.trial.TrialState.COMPLETE,),
        deepcopy=False
    )

    if completed_trials_gbs:
        mo.md(
            f"**Completed Trials: {len(completed_trials_gbs)} "
            f"| Best CV C-index: {study_gbs.best_value:.4f}**"
        )
    else:
        mo.md("Click **Run 40 Optuna Trials** to start optimization.")
    return (study_gbs,)


@app.cell
def _(study_gbs):
    study_gbs.best_params
    return


@app.cell
def _():
    # Visualize optuna runs
    # Reload the persisted study from disk

    loaded_study_gbs = optuna.load_study(
        study_name="gradient_boosting_survival_analysis",
        storage="sqlite:///pipeline_tuning.db",
    )

    complete_trials_gbs = loaded_study_gbs.get_trials(
        states=(optuna.trial.TrialState.COMPLETE,),
        deepcopy=False
    )

    mo.stop(
        len(complete_trials_gbs) == 0,
        mo.md("Run Optuna optimization to generate plots.")
    )

    history_plot_gbs = mo.ui.plotly(
        plot_optimization_history(loaded_study_gbs)
    )

    importance_plot_gbs = mo.ui.plotly(
        plot_param_importances(loaded_study_gbs)
    )

    slice_plot_gbs = mo.ui.plotly(
        plot_slice(loaded_study_gbs)
    )

    mo.vstack([
        mo.hstack(
            [history_plot_gbs, importance_plot_gbs],
            widths="equal"
        ),
        slice_plot_gbs
    ])
    return


@app.cell
def _(X_trn_df, preprocessor_fs, study_gbs, y_trn):
    best_gbc = GradientBoostingSurvivalAnalysis(
        loss="coxph",
        **study_gbs.best_params,
        random_state=42,
        verbose=0,
        n_iter_no_change=None
    )

    best_gbc_pipe = Pipeline([
        ("preprocessor", clone(preprocessor_fs)),
        ("model", best_gbc)
    ])

    best_gbc_pipe.fit(X_trn_df, y_trn)

    print("Gradient Boosting Survival Analysis fitted successfully.")
    return (best_gbc_pipe,)


@app.cell
def _(X_tst_df, best_gbc_pipe, y_tst):
    ci_gbc = best_gbc_pipe.score(
        X_tst_df,
        y_tst
    )

    print(
        f"Gradient Boosting Cox PH Test C-index: {ci_gbc:.4f}"
    )
    return


@app.cell
def _(X_tst_df, best_gbc_pipe, y_tst):
    # Permutation feature importance

    result_gbc = permutation_importance(
        best_gbc_pipe,
        X_tst_df,
        y_tst,
        scoring=cindex_scorer,
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )
    return (result_gbc,)


@app.cell
def _(
    MOCHA,
    X_tst_df,
    build_perm_importance_df,
    perm_df,
    plot_perm_bar,
    plot_perm_boxplot,
    result_gbc,
):
    def build_gbc_perm_importance_df(result, feature_names) -> pd.DataFrame:
        """Build a sorted summary DataFrame from sklearn permutation_importance output."""
        raw = result.importances  # shape: (n_features, n_repeats)
        df_perm = pd.DataFrame({
            "Feature": list(feature_names),
            "Mean": result.importances_mean,
            "Std": result.importances_std,
            "Median": np.median(raw, axis=1),
            "Min": raw.min(axis=1),
            "Max": raw.max(axis=1),
        })
        return df_perm.sort_values("Mean", ascending=False).reset_index(drop=True)


    def plot_gbc_perm_bar(
        perm_df: pd.DataFrame,
        *,
        top_n: int = 20,
        metric_label: str = "Importance (Score Drop when Permuted)",
    ) -> plt.Figure:
        """Plot horizontal bar chart of mean permutation importance ± 1 std."""
        plot_df = perm_df.head(top_n).iloc[::-1].copy()  # highest importance on top

        c_pos = MOCHA["cycle"][0]  # "#89b4fa" (Blue - helpful feature)
        c_neg = MOCHA["cycle"][3]  # "#f38ba8" (Red - negative / noisy feature)
        colors = [c_pos if v >= 0 else c_neg for v in plot_df["Mean"]]

        fig_h = max(4.2, 1.3 + 0.36 * len(plot_df))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        y_pos = np.arange(len(plot_df))
        ax.barh(
            y_pos,
            plot_df["Mean"],
            xerr=plot_df["Std"],
            height=0.62,
            color=colors,
            edgecolor=MOCHA["base"],
            linewidth=0.7,
            alpha=0.88,
            error_kw={
                "ecolor": MOCHA["subtext0"],
                "elinewidth": 1.3,
                "capsize": 3,
                "capthick": 1.2,
            },
            zorder=3,
        )

        # Zero reference line
        ax.axvline(0.0, color=MOCHA["overlay0"], linestyle="--", linewidth=1.2, zorder=2)

        # Direct numeric labels placed just past each bar + error bar
        max_span = max(
            float((plot_df["Mean"].abs() + plot_df["Std"]).max()),
            1e-4,
        )
        pad = max_span * 0.025
        for y, mean_v, std_v in zip(y_pos, plot_df["Mean"], plot_df["Std"]):
            if mean_v >= 0:
                ax.text(
                    mean_v + std_v + pad,
                    y,
                    f"{mean_v:+.4f}",
                    va="center",
                    ha="left",
                    color=MOCHA["text"],
                    fontsize=8.3,
                    fontweight="bold",
                )
            else:
                ax.text(
                    mean_v - std_v - pad,
                    y,
                    f"{mean_v:+.4f}",
                    va="center",
                    ha="right",
                    color=c_neg,
                    fontsize=8.3,
                    fontweight="bold",
                )

        # Dynamic x-limits so direct labels never clip
        x_min = min(float((plot_df["Mean"] - plot_df["Std"]).min()), 0.0)
        x_max = max(float((plot_df["Mean"] + plot_df["Std"]).max()), 0.0)
        span = max(x_max - x_min, 1e-4)
        ax.set_xlim(
            x_min - (span * 0.16 if x_min < 0 else span * 0.04),
            x_max + span * 0.16,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_df["Feature"], fontsize=9.2, color=MOCHA["text"])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlabel(metric_label)
        ax.set_title(
            f"Permutation Importance — Top {len(plot_df)} Features (Mean ± 1 Std, n_repeats={int(plot_df['Std'].notna().sum() > 0) and 10})",
            pad=14,
        )

        return fig


    def plot_gbc_perm_boxplot(
        result,
        feature_names,
        perm_df: pd.DataFrame,
        *,
        top_n: int = 20,
        metric_label: str = "Importance (Score Drop per Repeat)",
    ) -> plt.Figure:
        """Plot horizontal boxplots + individual repeat dots for permutation importance."""
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        top_features = list(perm_df.head(top_n)["Feature"])[::-1]  # highest on top
        data = [result_gbc.importances[name_to_idx[f]] for f in top_features]

        fig_h = max(4.2, 1.3 + 0.36 * len(top_features))
        fig, ax = plt.subplots(figsize=(10.5, fig_h))

        bp = ax.boxplot(
            data,
            vert=False,
            patch_artist=True,
            showfliers=False,
            widths=0.56,
            medianprops={"color": MOCHA["text"], "linewidth": 1.8},
            whiskerprops={"color": MOCHA["subtext0"], "linewidth": 1.1},
            capprops={"color": MOCHA["subtext0"], "linewidth": 1.1},
        )

        rng = np.random.default_rng(42)
        c_pos = MOCHA["cycle"][0]  # Blue
        c_neg = MOCHA["cycle"][3]  # Red

        for i, (box, vals) in enumerate(zip(bp["boxes"], data), start=1):
            med = float(np.median(vals))
            color = c_pos if med >= 0 else c_neg
            box.set_facecolor(color)
            box.set_alpha(0.32)
            box.set_edgecolor(color)
            box.set_linewidth(1.2)

            # Overlay each individual repeat run with subtle vertical jitter
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                vals,
                np.full_like(vals, i, dtype=float) + jitter,
                color=color,
                edgecolors=MOCHA["base"],
                linewidths=0.4,
                s=22,
                alpha=0.82,
                zorder=4,
            )

        ax.axvline(0.0, color=MOCHA["overlay0"], linestyle="--", linewidth=1.2, zorder=2)

        ax.set_yticks(np.arange(1, len(top_features) + 1))
        ax.set_yticklabels(top_features, fontsize=9.2, color=MOCHA["text"])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)

        ax.set_xlabel(metric_label)
        ax.set_title(
            f"Permutation Importance Distribution — Top {len(top_features)} Features",
            pad=14,
        )

        return fig


    # Build summary & render all three views in tabs
    perm_gbc_df = build_perm_importance_df(result_gbc, X_tst_df.columns)
    n_repeats_gbc = result_gbc.importances.shape[1]

    perm_gbc_bar_fig = plot_perm_bar(perm_gbc_df, top_n=20)
    perm_gbc_bar_fig.axes[0].set_title(
        f"Permutation Importance — Top {min(20, len(perm_gbc_df))} Features (Mean ± 1 Std, n_repeats={n_repeats_gbc})",
        pad=14,
    )

    mo.ui.tabs({
        "Bar Chart (Mean ± Std)": perm_gbc_bar_fig,
        "Distribution (Boxplot)": plot_perm_boxplot(
            result_gbc, X_tst_df.columns, perm_gbc_df, top_n=20
        ),
        "Summary Table": mo.ui.table(
            perm_df.assign(
                **{
                    c: perm_gbc_df[c].round(5)
                    for c in ["Mean", "Std", "Median", "Min", "Max"]
                }
            ),
            selection=None,
        ),
    })
    return (perm_gbc_df,)


@app.cell
def _(best_gbc_pipe):
    feature_names = (
        best_gbc_pipe
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    gbc_builtin_importance = (
        pd.Series(
            best_gbc_pipe.named_steps["model"].feature_importances_,
            index=feature_names,
            name="importance"
        )
        .sort_values(ascending=False)
    )

    round(gbc_builtin_importance, 4)
    return


@app.cell
def _(X_tst_df, result_gbc):
    gbc_importance = (
        pd.DataFrame({
            "feature": X_tst_df.columns,
            "importance_mean": result_gbc.importances_mean,
            "importance_std": result_gbc.importances_std
        })
        .sort_values(
            "importance_mean",
            ascending=False
        )
    )

    round(gbc_importance, 4)
    return


@app.cell
def _(X_tst_df, best_gbc_pipe):
    # Retrieve fitted components
    gbc_preprocessor = best_gbc_pipe.named_steps["preprocessor"]
    gbc = best_gbc_pipe.named_steps["model"]

    # Transform test data using the fitted preprocessor
    X_tst_gbc_prp = gbc_preprocessor.transform(X_tst_df)
    return X_tst_gbc_prp, gbc


@app.cell
def _(gbc):
    # Verify that the model was trained with the Cox partial-likelihood loss
    assert gbc.loss == "coxph", (
        "predict_survival_function requires loss='coxph'."
    )
    return


@app.cell
def _(X_tst_df, X_tst_gbc_prp, gbc):
    # Select seven customers spanning the predicted risk distribution

    # Calculate predicted risk scores
    risk_scores_gbc = gbc.predict(X_tst_gbc_prp)

    # Select customers across the risk distribution
    n_customers = min(7, len(X_tst_df))

    risk_order = np.argsort(risk_scores_gbc)

    selected_positions = risk_order[
        np.linspace(
            0,
            len(risk_order) - 1,
            n_customers
        ).round().astype(int)
    ]

    # Selected customer data
    X_samples_gbc_prp = X_tst_gbc_prp.iloc[selected_positions]

    sample_summary_gbc = pd.DataFrame({
        "customer_index": X_tst_df.index[selected_positions],
        "predicted_risk": risk_scores_gbc[selected_positions]
    })

    round(sample_summary_gbc, 3)
    return X_samples_gbc_prp, n_customers, sample_summary_gbc


@app.cell
def _(X_samples_gbc_prp, gbc):
    # Predict survival probabilities
    survival_probs_gbc = gbc.predict_survival_function(
        X_samples_gbc_prp,
        return_array=True
    )

    # Corresponding time points
    time_points_gbc = gbc.unique_times_

    print("Survival probability array:", survival_probs_gbc.shape)
    print("Number of time points:", len(time_points_gbc))
    return survival_probs_gbc, time_points_gbc


@app.cell
def _(
    MOCHA,
    n_customers,
    sample_summary_gbc,
    survival_probs_gbc,
    time_points_gbc,
):
    # Prepend (t=0, S=1.0) so curves anchor cleanly at the origin
    if time_points_gbc[0] > 0:
        plot_times_gbc = np.insert(time_points_gbc, 0, 0.0)
        plot_survival_gbc = np.column_stack([
            np.ones(len(survival_probs_gbc)),
            survival_probs_gbc,
        ])
    else:
        plot_times_gbc = time_points_gbc
        plot_survival_gbc = survival_probs_gbc

    # Ordered risk-spectrum colors (low risk Green -> high risk Red)
    _gbc_cmap = LinearSegmentedColormap.from_list(
        "mocha_gbc_risk",
        ["#a6e3a1", "#94e2d5", "#89b4fa", "#f9e2af", "#fab387", "#f38ba8"],
    )
    gbc_colors = [
        _gbc_cmap(v)
        for v in np.linspace(0.0, 1.0, max(n_customers, 1))
    ]

    sample_labels_gbc = [
        f"Customer {idx}  (risk={risk:.2f})"
        for idx, risk in zip(
            sample_summary_gbc["customer_index"],
            sample_summary_gbc["predicted_risk"],
        )
    ]


    def plot_gbc_combined(
        times: np.ndarray,
        surv_mat: np.ndarray,
        labels: list[str],
        colors: list,
        *,
        ref_prob: float | None = 0.50,
        title: str = "Gradient Boosting Survival — Customer Survival Curves Across Risk Spectrum",
    ) -> plt.Figure:
        """Plot all sampled GBS customer survival curves colored by risk rank."""
        fig, ax = plt.subplots(figsize=(11.2, 5.8))

        for i, label in enumerate(labels):
            ax.step(
                times,
                surv_mat[i],
                where="post",
                color=colors[i],
                linewidth=2.3,
                alpha=0.92,
                label=label,
                zorder=3,
            )

        max_x = float(times[-1])
        if ref_prob is not None:
            ax.hlines(
                y=ref_prob,
                xmin=0,
                xmax=max_x,
                linestyles="--",
                colors=MOCHA["overlay0"],
                linewidth=1.3,
                zorder=1,
            )
            ax.text(
                max_x * 1.008,
                ref_prob,
                f"{ref_prob * 100:.0f}%",
                va="center",
                ha="left",
                color=MOCHA["subtext0"],
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_xlim(0, max_x * 1.06)
        ax.set_ylim(0.0, 1.04)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        ax.set_xlabel(r"Tenure $t$ (Months)")
        ax.set_ylabel(r"Predicted Survival Probability $\hat{S}(t \mid x)$")
        ax.set_title(title, pad=16)

        # Sidebar legend stays clear of all 7 curves
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            title="Low → High Risk",
            title_fontsize=9.2,
            fontsize=8.9,
            frameon=True,
        )

        return fig


    plot_gbc_combined(
        plot_times_gbc,
        plot_survival_gbc,
        sample_labels_gbc,
        gbc_colors,
        ref_prob=0.50,
    )
    return gbc_colors, plot_survival_gbc, plot_times_gbc, sample_labels_gbc


@app.cell
def _(MOCHA, gbc_colors, plot_survival_gbc, plot_times_gbc, sample_labels_gbc):
    def plot_gbc_individual_grid(
        times: np.ndarray,
        surv_mat: np.ndarray,
        labels: list[str],
        colors: list,
        *,
        n_cols: int = 3,
        ref_prob: float | None = 0.50,
        suptitle: str = "Gradient Boosting Survival — Individual Customer Curves (with Cohort Context)",
    ) -> plt.Figure:
        """Plot each sampled GBS customer curve individually against ghosted cohort curves."""
        n = len(labels)
        n_rows = math.ceil(n / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12.2, 3.6 * n_rows),
            sharex=True,
            sharey=True,
        )
        axes_flat = np.atleast_1d(axes).ravel()
        max_x = float(times[-1])

        for i in range(n):
            ax = axes_flat[i]
            color = colors[i]

            # Ghost the other sampled customers softly for instant cohort context
            for j in range(n):
                if j != i:
                    ax.step(
                        times,
                        surv_mat[j],
                        where="post",
                        color=MOCHA["surface1"],
                        linewidth=1.0,
                        alpha=0.55,
                        zorder=1,
                    )

            # Soft fill + bold curve for the highlighted customer
            ax.fill_between(
                times,
                0,
                surv_mat[i],
                step="post",
                color=color,
                alpha=0.11,
                linewidth=0,
                zorder=2,
            )
            ax.step(
                times,
                surv_mat[i],
                where="post",
                color=color,
                linewidth=2.3,
                zorder=3,
            )

            # Optional 50% median survival threshold line + crossing dot
            if ref_prob is not None:
                ax.axhline(ref_prob, color=MOCHA["overlay0"], linestyle=":", linewidth=1.1, zorder=1)
                cross_idx = np.where(surv_mat[i] <= ref_prob)[0]
                if len(cross_idx) > 0:
                    tx = float(times[cross_idx[0]])
                    sy = float(surv_mat[i][cross_idx[0]])
                    ax.scatter([tx], [sy], color=color, edgecolors=MOCHA["base"], s=34, zorder=4)
                    ax.vlines(tx, 0, sy, linestyles=":", colors=color, linewidth=1.2, alpha=0.85)

            # End-of-window survival readout inside top-right corner
            end_s = float(surv_mat[i, -1]) * 100
            ax.text(
                0.97,
                0.93,
                f"S({max_x:.0f}m) = {end_s:.0f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=color,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor=MOCHA["mantle"],
                    edgecolor=MOCHA["surface1"],
                    alpha=0.9,
                ),
            )

            ax.set_title(labels[i], fontsize=10.2, fontweight="bold", color=MOCHA["text"], pad=8)
            ax.set_xlim(0, max_x * 1.03)
            ax.set_ylim(0.0, 1.04)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

            # Label outer axes only to avoid clutter
            row_idx, col_idx = divmod(i, n_cols)
            if col_idx == 0:
                ax.set_ylabel(r"$\hat{S}(t \mid x)$", fontsize=9.8)
            if row_idx == n_rows - 1 or i >= n - n_cols:
                ax.set_xlabel("Tenure (Months)", fontsize=9.5)

        # Hide unused grid slots
        for ax in axes_flat[n:]:
            ax.set_visible(False)

        fig.suptitle(
            suptitle,
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.02,
            ha="left",
        )

        return fig


    plot_gbc_individual_grid(
        plot_times_gbc,
        plot_survival_gbc,
        sample_labels_gbc,
        gbc_colors,
        n_cols=3,
        ref_prob=0.50,
    )
    return


@app.cell
def _(sample_summary_gbc, survival_probs_gbc, time_points_gbc):
    survival_df_gbc = pd.DataFrame(
        survival_probs_gbc.T,
        index=time_points_gbc,
        columns=[
            f"Customer_{idx}"
            for idx in sample_summary_gbc["customer_index"]
        ]
    )

    survival_df_gbc.index.name = "tenure"

    round(survival_df_gbc.head(10), 3)
    return (survival_df_gbc,)


@app.cell
def _(survival_df_gbc):
    selected_tenures = [6, 12, 18, 24, 36, 48]

    survival_at_tenure_gbc = (
        survival_df_gbc
        .reindex(selected_tenures, method="nearest")
    )

    round(survival_at_tenure_gbc, 3)
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ## Random Survival Forest vs. Gradient Boosting Survival Model

      ### 1. Actual vs. predicted survival
      Compare model-predicted survival curves with Kaplan–Meier estimates derived from actual test outcomes.
      We'll do this for low-, medium-, and high-risk customer groups.

      ### 2. Survival probability calibration
      Evaluate time-dependent Brier scores, Integrated Brier Score (IBS), and calibration plots at selected tenure horizons.

      ### Customer characteristics
      Investigate important predictors using permutation importance and partial dependence plots (PDPs).
      """)
      ]
    )
    return


@app.cell
def _(best_gbc_pipe, best_pipe):
    # Define the common column names and model references:

    EVENT_COL = "Churn"
    TIME_COL = "tenure"

    models = {
        "RSF": best_pipe,
        "GBS": best_gbc_pipe
    }
    return EVENT_COL, TIME_COL


@app.cell
def _(TIME_COL, y_trn, y_tst):
    # Define the evaluation time points

    train_times = y_trn[TIME_COL]
    test_times = y_tst[TIME_COL]

    time_lower = max(
        np.percentile(test_times, 10),
        np.min(train_times)
    )

    time_upper = min(
        np.percentile(test_times, 90),
        np.nextafter(np.max(train_times), -np.inf)
    )

    if time_lower >= time_upper:
        raise ValueError(
            "Insufficient common follow-up time range "
            "between training and test data."
        )

    evaluation_times = np.linspace(
        time_lower,
        time_upper,
        50
    )

    evaluation_times
    return evaluation_times, test_times, train_times


@app.function
# Create a reusable prediction function

def predict_survival_data(
    fitted_pipe,
    X,
    times
):
    preprocessor = fitted_pipe.named_steps["preprocessor"]
    estimator = fitted_pipe.named_steps["model"]

    X_processed = preprocessor.transform(X)

    # Individual survival functions
    survival_functions = estimator.predict_survival_function(
        X_processed
    )

    # Evaluate all functions at the requested time points
    survival_probabilities = np.vstack([
        fn(times)
        for fn in survival_functions
    ])

    # Individual risk scores
    risk_scores = estimator.predict(X_processed)

    return {
        "survival": survival_probabilities,
        "risk": risk_scores
    }


@app.cell
def _(X_tst_df, best_gbc_pipe, best_pipe, evaluation_times):
    # Generate predictions for both models:

    rsf_predictions = predict_survival_data(
        best_pipe,
        X_tst_df,
        evaluation_times
    )

    gbs_predictions = predict_survival_data(
        best_gbc_pipe,
        X_tst_df,
        evaluation_times
    )
    return gbs_predictions, rsf_predictions


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      #### Compare actual vs. predicted survival
      Here we want to answer:

      Do the survival curves predicted by our models resemble the survival patterns actually observed among customers?

      A useful approach is to divide customers into four risk groups based on their predicted risk scores.

      For each group, we'll plot:
      - The average predicted survival curve.
      - The observed Kaplan–Meier survival curve using the actual test outcomes.
      The Kaplan–Meier estimator accounts for right-censored observations rather than treating them as churn events.
      """)
    ])
    return


@app.function
# Create a helper for evaluating Kaplan–Meier curves

def evaluate_km_curve(km_times, km_survival, query_times):

    indices = np.searchsorted(
        km_times,
        query_times,
        side="right"
    ) - 1

    probabilities = np.ones(len(query_times))

    valid = indices >= 0

    probabilities[valid] = km_survival[
        indices[valid]
    ]

    return probabilities


@app.cell
def _(
    EVENT_COL,
    MOCHA,
    TIME_COL,
    evaluation_times,
    gbs_predictions,
    rsf_predictions,
    y_tst,
):
    def plot_observed_vs_predicted(
        model_name: str,
        predictions: dict,
        y_test,
        times: np.ndarray,
        *,
        n_groups: int = 4,
        show_ci: bool = True,
    ) -> plt.Figure:
        """Plot observed KM vs. mean predicted survival across predicted risk quartiles."""
        risk_scores = np.asarray(predictions["risk"])
        survival_probs = np.asarray(predictions["survival"])
        n_groups = min(n_groups, len(risk_scores))

        # Distinct, descriptive labels for 4 quartiles (with generic fallback)
        if n_groups == 4:
            group_labels = [
                "Q1 — Lowest Risk",
                "Q2 — Low-Mid Risk",
                "Q3 — Mid-High Risk",
                "Q4 — Highest Risk",
            ]
        else:
            group_labels = [
                f"Q{i} — {'Lowest' if i == 1 else 'Highest' if i == n_groups else f'Group {i}'} Risk"
                for i in range(1, n_groups + 1)
            ]

        risk_groups = pd.qcut(
            pd.Series(risk_scores).rank(method="first"),
            q=n_groups,
            labels=group_labels,
        )

        # Color ramp for predicted curves across risk tiers: Green -> Teal -> Peach -> Red
        tier_palette = [
            MOCHA["cycle"][2],  # Green  (lowest risk)
            MOCHA["cycle"][5],  # Teal   (low-mid)
            MOCHA["cycle"][1],  # Peach  (mid-high)
            MOCHA["cycle"][3],  # Red    (highest risk)
        ]
        c_obs = MOCHA["text"]  # "#cdd6f4" crisp observed baseline in every panel

        n_cols = 2
        n_rows = math.ceil(n_groups / n_cols)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(11.8, 4.1 * n_rows),
            sharex=True,
            sharey=True,
            layout="none",
        )
        axes_flat = np.atleast_1d(axes).ravel()

        maes = []
        max_t = float(times[-1])

        for i, group in enumerate(group_labels):
            ax = axes_flat[i]
            c_pred = tier_palette[i % len(tier_palette)]
            mask = risk_groups.to_numpy() == group

            predicted_mean = survival_probs[mask].mean(axis=0)
            y_group = y_test[mask]
            events = y_group[EVENT_COL].astype(bool)
            durations = y_group[TIME_COL]

            # Observed Kaplan-Meier curve evaluated at the shared time grid
            km_times, km_survival = kaplan_meier_estimator(events, durations)
            observed_survival = evaluate_km_curve(km_times, km_survival, times)

            # Calibration error metric for this quartile
            mae = float(np.nanmean(np.abs(observed_survival - predicted_mean)))
            maes.append(mae)

            # Optional 95% confidence band around Observed KM (helps spot real miscalibration vs. noise)
            if show_ci and mask.sum() >= 10:
                kmf_q = KaplanMeierFitter().fit(durations=durations, event_observed=events)
                ci = kmf_q.confidence_interval_
                ci_low = np.interp(times, ci.index, ci.iloc[:, 0])
                ci_high = np.interp(times, ci.index, ci.iloc[:, 1])
                ax.fill_between(
                    times,
                    ci_low,
                    ci_high,
                    step="post",
                    color=MOCHA["surface1"],
                    alpha=0.38,
                    linewidth=0,
                    zorder=1,
                )

            # Shaded calibration gap between observed and predicted
            ax.fill_between(
                times,
                observed_survival,
                predicted_mean,
                step="post",
                color=c_pred,
                alpha=0.14,
                linewidth=0,
                zorder=2,
            )

            # Observed KM (solid) & Mean Predicted (dashed)
            ax.step(
                times,
                observed_survival,
                where="post",
                color=c_obs,
                linewidth=2.3,
                zorder=3,
            )
            ax.step(
                times,
                predicted_mean,
                where="post",
                color=c_pred,
                linewidth=2.2,
                linestyle="--",
                zorder=4,
            )

            # Compact stats badge inside bottom-left corner
            n_cust = int(mask.sum())
            n_evt = int(events.sum())
            evt_pct = (n_evt / n_cust * 100) if n_cust else 0.0
            ax.text(
                0.03,
                0.06,
                f"n={n_cust:,} · churned={n_evt:,} ({evt_pct:.0f}%) · MAE={mae:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.3,
                color=MOCHA["text"],
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor=MOCHA["mantle"],
                    edgecolor=MOCHA["surface1"],
                    alpha=0.9,
                ),
                zorder=5,
            )

            ax.set_title(group, fontsize=10.8, fontweight="bold", color=c_pred, pad=8)
            ax.set_xlim(0, max_t * 1.02)
            ax.set_ylim(0.0, 1.04)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

            row_idx, col_idx = divmod(i, n_cols)
            if col_idx == 0:
                ax.set_ylabel(r"Survival Probability $\hat{S}(t)$", fontsize=9.8)
            if row_idx == n_rows - 1 or i >= n_groups - n_cols:
                ax.set_xlabel("Tenure (Months)", fontsize=9.6)

        # Hide unused slots if n_groups is odd
        for ax in axes_flat[n_groups:]:
            ax.set_visible(False)

        # Single shared legend above the grid
        legend_handles = [
            Line2D([0], [0], color=c_obs, lw=2.3, label="Observed Kaplan–Meier"),
            Line2D([0], [0], color=MOCHA["cycle"][1], lw=2.2, ls="--", label="Mean Predicted (colored by quartile)"),
            Patch(facecolor=MOCHA["surface1"], alpha=0.45, label="Observed 95% CI"),
            Patch(facecolor=MOCHA["cycle"][1], alpha=0.22, label="Calibration Gap"),
        ]
        # Reserve explicit vertical bands: suptitle -> legend -> Q1/Q2 subplot titles
        fig.subplots_adjust(
            top=0.81,
            bottom=0.09,
            left=0.07,
            right=0.98,
            hspace=0.28,
            wspace=0.08,
        )

        fig.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(0.065, 0.915),
            ncol=4,
            frameon=True,
            fontsize=8.9,
            columnspacing=1.3,
        )

        overall_mae = float(np.mean(maes))
        fig.suptitle(
            f"{model_name}: Observed vs. Predicted Survival by Risk Quartile  (Overall MAE = {overall_mae:.3f})",
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.065,
            ha="left",
            y=0.965,
        )

        return fig

    # Flip cleanly between the two models in marimo tabs
    mo.ui.tabs({
        "Random Survival Forest": plot_observed_vs_predicted(
            model_name="Random Survival Forest",
            predictions=rsf_predictions,
            y_test=y_tst,
            times=evaluation_times,
        ),
        "Gradient Boosting Survival": plot_observed_vs_predicted(
            model_name="Gradient Boosting Survival",
            predictions=gbs_predictions,
            y_test=y_tst,
            times=evaluation_times,
        ),
    })
    return


@app.cell
def _():
    mo.vstack([
      mo.md(r"""
      ### Evaluate survival probability calibration


      A model might rank customers very well (high C-index), but its predicted survival probabilities might still be inaccurate.

      For example, suppose the GBS model predicts a 12-month survival probability of 0.80 for a group of customers. We would like the observed survival probability at 12 months to be reasonably close to 0.80.

      We'll use two complementary approaches.
      3.1 Calculate the time-dependent Brier score
      The Brier score measures the squared prediction error at a particular time point. Scikit-survival uses IPCW to account for right censoring.

      The Integrated Brier Score (IBS) summarizes the time-dependent Brier scores over the selected evaluation period. Lower values indicate better overall predictive accuracy.
      """)
    ])
    return


@app.cell
def _(test_times, train_times):
    # Check whether the test follow-up times are supported by the training data

    train_support = (
        np.min(train_times),
        np.max(train_times)
    )

    test_support = (
        np.min(test_times),
        np.max(test_times)
    )

    brier_support_valid = (
        test_support[0] >= train_support[0]
        and test_support[1] <= train_support[1]
    )

    print("Training follow-up range:", train_support)
    print("Test follow-up range:", test_support)
    print("Valid IPCW support:", brier_support_valid)
    return (brier_support_valid,)


@app.cell
def _():
    mo.md(r"""
    If IPCW support is False, do not calculate the Briar score, instead revisit the data split or evaluation design
    """)
    return


@app.cell
def _(brier_support_valid):
    # Calculate Brier scores and IBS if Valid; Create a re-usable function

    def evaluate_brier_score(
        model_name,
        fitted_pipe,
        predictions,
        y_train,
        y_test,
        X_test,
        times
    ):

        if not brier_support_valid:
            raise ValueError(
                "Test follow-up times extend outside "
                "training follow-up support. IPCW Brier "
                "evaluation is not valid."
            )

        # Time-dependent Brier score
        brier_times, brier_scores = brier_score(
            y_train,
            y_test,
            predictions["survival"],
            times
        )

        # Integrated Brier Score
        ibs = integrated_brier_score(
            y_train,
            y_test,
            predictions["survival"],
            times
        )

        # C-index for reference
        cindex = fitted_pipe.score(
            X_test,
            y_test
        )

        print(f"\n{model_name}")
        print("-" * 45)
        print(f"C-index:          {cindex:.4f}")
        print(f"Integrated Brier: {ibs:.4f}")

        return {
            "model": model_name,
            "cindex": cindex,
            "ibs": ibs,
            "brier_times": brier_times,
            "brier_scores": brier_scores
        }

    return (evaluate_brier_score,)


@app.cell
def _(
    X_tst_df,
    best_pipe,
    evaluate_brier_score,
    evaluation_times,
    rsf_predictions,
    y_trn,
    y_tst,
):
    rsf_brier = evaluate_brier_score(
        model_name="Random Survival Forest",
        fitted_pipe=best_pipe,
        predictions=rsf_predictions,
        y_train=y_trn,
        y_test=y_tst,
        X_test=X_tst_df,
        times=evaluation_times
    )
    return (rsf_brier,)


@app.cell
def _(
    X_tst_df,
    best_gbc_pipe,
    evaluate_brier_score,
    evaluation_times,
    gbs_predictions,
    y_trn,
    y_tst,
):
    gbs_brier = evaluate_brier_score(
        model_name="Gradient Boosting Survival",
        fitted_pipe=best_gbc_pipe,
        predictions=gbs_predictions,
        y_train=y_trn,
        y_test=y_tst,
        X_test=X_tst_df,
        times=evaluation_times
    )
    return (gbs_brier,)


@app.cell
def _(MOCHA, gbs_brier, rsf_brier):
    # Plot time-dependent Brier scores to see how prediction accuracy changes over the customer tenure period.

    def _compute_ibs(times: np.ndarray, scores: np.ndarray) -> float:
        """Compute Integrated Brier Score (time-averaged area under the Brier curve)."""
        t = np.asarray(times, dtype=float)
        s = np.asarray(scores, dtype=float)
        span = float(t[-1] - t[0])
        if span <= 0:
            return float(np.mean(s))
        integrate = getattr(np, "trapezoid", np.trapezoid)
        return float(integrate(s, t) / span)


    def plot_brier_scores(
        result: dict,
        *,
        color: str | None = None,
        show_baseline: bool = True,
    ) -> plt.Figure:
        """Plot a single model's time-dependent Brier score curve with IBS and peak marker."""
        times = np.asarray(result["brier_times"], dtype=float)
        scores = np.asarray(result["brier_scores"], dtype=float)
        ibs = float(result.get("ibs", _compute_ibs(times, scores)))
        line_color = color or MOCHA["cycle"][0]  # Blue default

        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi

        # Soft fill under the curve highlights cumulative error over tenure
        ax.fill_between(
            times,
            0,
            scores,
            color=line_color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            times,
            scores,
            color=line_color,
            linewidth=2.3,
            marker="o",
            markersize=3.5,
            markeredgecolor=MOCHA["base"],
            markeredgewidth=0.4,
            label=f"{result['model']}  (IBS = {ibs:.3f})",
            zorder=3,
        )

        # Mark the worst (highest) Brier score across tenure
        peak_idx = int(np.argmax(scores))
        t_peak, s_peak = float(times[peak_idx]), float(scores[peak_idx])
        ax.scatter(
            [t_peak],
            [s_peak],
            color=MOCHA["cycle"][3],  # Red marker for highest error
            edgecolors=MOCHA["base"],
            linewidths=0.9,
            s=52,
            zorder=4,
        )
        ax.annotate(
            f"Peak: {s_peak:.3f} at {t_peak:.0f}m",
            xy=(t_peak, s_peak),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=MOCHA["cycle"][3],
        )

        # Optional 0.25 coin-flip reference line
        if show_baseline:
            ax.axhline(
                0.25,
                color=MOCHA["overlay0"],
                linestyle="--",
                linewidth=1.3,
                label="Uninformative Baseline (0.25)",
                zorder=2,
            )

        y_top = max(float(scores.max()) * 1.18, 0.275 if show_baseline else 0.05)
        ax.set_xlim(float(times.min()), float(times.max()))
        ax.set_ylim(0.0, y_top)

        ax.set_xlabel("Tenure (Months)")
        ax.set_ylabel("Brier Score  (lower is better)")
        ax.set_title(f"{result['model']} — Time-Dependent Brier Score", pad=36)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=2,
            frameon=True,
            columnspacing=1.4,
        )

        return fig


    def plot_brier_comparison(
        results: list[dict],
        *,
        show_baseline: bool = True,
    ) -> plt.Figure:
        """Overlay time-dependent Brier score curves for multiple models."""
        fig, ax = plt.subplots()  # Inherits (10.5, 5.8) figsize & 144 dpi
        palette = [MOCHA["cycle"][0], MOCHA["cycle"][1], MOCHA["cycle"][2], MOCHA["cycle"][4]]

        max_score = 0.0
        min_t, max_t = np.inf, -np.inf

        for i, res in enumerate(results):
            times = np.asarray(res["brier_times"], dtype=float)
            scores = np.asarray(res["brier_scores"], dtype=float)
            ibs = float(res.get("ibs", _compute_ibs(times, scores)))
            color = palette[i % len(palette)]

            max_score = max(max_score, float(scores.max()))
            min_t = min(min_t, float(times.min()))
            max_t = max(max_t, float(times.max()))

            ax.plot(
                times,
                scores,
                color=color,
                linewidth=2.3,
                marker="o",
                markersize=3.2,
                markeredgecolor=MOCHA["base"],
                markeredgewidth=0.35,
                label=f"{res['model']}  (IBS = {ibs:.3f})",
                zorder=3,
            )

        if show_baseline:
            ax.axhline(
                0.25,
                color=MOCHA["overlay0"],
                linestyle="--",
                linewidth=1.3,
                label="Baseline (0.25)",
                zorder=2,
            )

        y_top = max(max_score * 1.15, 0.275 if show_baseline else 0.05)
        ax.set_xlim(min_t, max_t)
        ax.set_ylim(0.0, y_top)

        ax.set_xlabel("Tenure (Months)")
        ax.set_ylabel("Brier Score  (lower is better)")
        ax.set_title("Time-Dependent Brier Score — Model Comparison", pad=36)

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=min(len(results) + int(show_baseline), 3),
            frameon=True,
            columnspacing=1.3,
        )

        return fig


    mo.ui.tabs({
        "Model Comparison": plot_brier_comparison([rsf_brier, gbs_brier]),
        "Random Survival Forest": plot_brier_scores(rsf_brier, color=MOCHA["cycle"][0]),
        "Gradient Boosting Survival": plot_brier_scores(gbs_brier, color=MOCHA["cycle"][1]),
    })
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Create survival calibration plots

      Create a more direct probability calibration plot.

      For this, we will select three tenure horizons:
      - Early tenure.
      - Middle tenure.
      - Later tenure.
      At each horizon:
      1. Obtain each customer's predicted survival probability.
      2. Divide customers into five groups according to their predicted survival probabilities.
      3. Calculate the mean predicted survival probability for each group.
      4. Estimate the observed survival probability using Kaplan–Meier.
      5. Plot observed against predicted probabilities.

      The diagonal represents perfect calibration.

      """)
      ]
    )
    return


@app.cell
def _(
    EVENT_COL,
    MOCHA,
    TIME_COL,
    evaluation_times,
    gbs_predictions,
    rsf_predictions,
    y_tst,
):
    def compute_calibration_df(
        model_name: str,
        predictions: dict,
        y_test,
        times: np.ndarray,
        *,
        n_bins: int = 5,
        quantiles=(0.25, 0.50, 0.75),
    ) -> pd.DataFrame:
        """Compute binned observed KM (with 95% CI) vs. predicted survival at 3 horizons."""
        survival_probs = np.asarray(predictions["survival"])
        horizon_indices = np.unique(
            np.round(np.quantile(np.arange(len(times)), quantiles)).astype(int)
        )
        stage_names = ["Early", "Middle", "Later"]

        records = []
        for i, (h_idx, horizon) in enumerate(zip(horizon_indices, times[horizon_indices])):
            predicted = survival_probs[:, h_idx]
            n_current_bins = min(n_bins, len(predicted))

            bins = pd.qcut(
                pd.Series(predicted).rank(method="first"),
                q=n_current_bins,
                labels=False,
            )

            stage = stage_names[i] if i < len(stage_names) else f"H{i + 1}"
            for bin_id in sorted(bins.unique()):
                mask = bins.to_numpy() == bin_id
                pred_mean = float(predicted[mask].mean())

                y_group = y_test[mask]
                events = y_group[EVENT_COL].astype(bool)
                durations = y_group[TIME_COL]

                km_times, km_survival = kaplan_meier_estimator(events, durations)
                observed = float(evaluate_km_curve(km_times, km_survival, np.array([horizon]))[0])

                # 95% CI from lifelines KaplanMeierFitter at this exact horizon
                ci_low, ci_high = observed, observed
                if mask.sum() >= 10:
                    kmf_b = KaplanMeierFitter().fit(durations=durations, event_observed=events)
                    ci = kmf_b.confidence_interval_
                    ci_low = float(np.interp(horizon, ci.index, ci.iloc[:, 0]))
                    ci_high = float(np.interp(horizon, ci.index, ci.iloc[:, 1]))

                records.append({
                    "model": model_name,
                    "stage": stage,
                    "horizon": float(horizon),
                    "bin": int(bin_id) + 1,
                    "n_customers": int(mask.sum()),
                    "predicted_survival": pred_mean,
                    "observed_survival": observed,
                    "ci_low": min(ci_low, observed),
                    "ci_high": max(ci_high, observed),
                    "abs_error": abs(observed - pred_mean),
                })

        return pd.DataFrame(records)


    def plot_survival_calibration(
        cal_df: pd.DataFrame,
        *,
        color: str | None = None,
        title: str | None = None,
    ) -> plt.Figure:
        """Plot a single model's 3-horizon calibration curve with 95% CI error bars."""
        c_model = color or MOCHA["cycle"][0]  # Blue default
        horizons = list(dict.fromkeys(zip(cal_df["stage"], cal_df["horizon"])))
        model_name = cal_df["model"].iloc[0]

        fig, axes = plt.subplots(
            1,
            len(horizons),
            figsize=(13.5, 4.9),
            sharex=True,
            sharey=True,
            layout="none",
        )
        axes = np.atleast_1d(axes)

        for ax, (stage, horizon) in zip(axes, horizons):
            sub = cal_df.loc[cal_df["horizon"] == horizon].sort_values("predicted_survival")
            x = sub["predicted_survival"].to_numpy()
            y = sub["observed_survival"].to_numpy()
            w = sub["n_customers"].to_numpy()
            ece = float(np.average(np.abs(y - x), weights=w))

            yerr = np.vstack([y - sub["ci_low"].to_numpy(), sub["ci_high"].to_numpy() - y])

            # Perfect calibration diagonal
            ax.plot([0, 1], [0, 1], linestyle="--", color=MOCHA["overlay0"], linewidth=1.3, zorder=1)

            # Calibration curve + 95% KM error bars
            ax.plot(x, y, color=c_model, linewidth=2.0, alpha=0.85, zorder=2)
            ax.errorbar(
                x,
                y,
                yerr=yerr,
                fmt="o",
                color=c_model,
                markeredgecolor=MOCHA["base"],
                markeredgewidth=0.7,
                markersize=6.5,
                ecolor=MOCHA["subtext0"],
                elinewidth=1.2,
                capsize=3,
                zorder=3,
            )

            # ECE badge inside top-left corner
            ax.text(
                0.04,
                0.94,
                f"ECE = {ece:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color=c_model,
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    facecolor=MOCHA["mantle"],
                    edgecolor=MOCHA["surface1"],
                    alpha=0.92,
                ),
            )

            ax.set_title(f"{stage} Tenure  (t = {horizon:.0f} mos)", fontsize=10.6, fontweight="bold", pad=10)
            ax.set_xlabel("Mean Predicted Survival", fontsize=9.8)
            ax.set_xlim(0.0, 1.03)
            ax.set_ylim(0.0, 1.03)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, axis="both", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        axes[0].set_ylabel("Observed KM Survival", fontsize=9.8)

        fig.subplots_adjust(top=0.76, bottom=0.14, left=0.06, right=0.98, wspace=0.12)

        handles = [
            Line2D([0], [0], color=c_model, lw=2.0, marker="o", ms=6.5, label=f"{model_name} (binned mean ± 95% CI)"),
            Line2D([0], [0], color=MOCHA["overlay0"], lw=1.3, ls="--", label="Perfect calibration (y = x)"),
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.06, 0.89),
            ncol=2,
            frameon=True,
            fontsize=9.0,
            columnspacing=1.5,
        )
        fig.suptitle(
            title or f"{model_name}: Survival Probability Calibration",
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.06,
            ha="left",
            y=0.96,
        )

        return fig


    def plot_calibration_comparison(cal_dfs: list[pd.DataFrame]) -> plt.Figure:
        """Overlay two models' calibration curves at each tenure horizon."""
        palette = [MOCHA["cycle"][0], MOCHA["cycle"][1], MOCHA["cycle"][2]]
        horizons = list(dict.fromkeys(zip(cal_dfs[0]["stage"], cal_dfs[0]["horizon"])))

        fig, axes = plt.subplots(
            1,
            len(horizons),
            figsize=(13.5, 4.9),
            sharex=True,
            sharey=True,
            layout="none",
        )
        axes = np.atleast_1d(axes)
        handles = []

        for m_idx, df_m in enumerate(cal_dfs):
            color = palette[m_idx % len(palette)]
            m_name = df_m["model"].iloc[0]
            mean_ece = float(np.average(df_m["abs_error"], weights=df_m["n_customers"]))
            handles.append(
                Line2D([0], [0], color=color, lw=2.1, marker="o", ms=6, label=f"{m_name}  (ECE = {mean_ece:.3f})")
            )

            for ax, (_, horizon) in zip(axes, horizons):
                sub = df_m.loc[df_m["horizon"] == horizon].sort_values("predicted_survival")
                ax.plot(
                    sub["predicted_survival"],
                    sub["observed_survival"],
                    color=color,
                    linewidth=2.1,
                    marker="o",
                    markersize=6.0,
                    markeredgecolor=MOCHA["base"],
                    markeredgewidth=0.6,
                    alpha=0.92,
                    zorder=3 + m_idx,
                )

        handles.append(
            Line2D([0], [0], color=MOCHA["overlay0"], lw=1.3, ls="--", label="Perfect calibration (y = x)")
        )

        for ax, (stage, horizon) in zip(axes, horizons):
            ax.plot([0, 1], [0, 1], linestyle="--", color=MOCHA["overlay0"], linewidth=1.3, zorder=1)
            ax.set_title(f"{stage} Tenure  (t = {horizon:.0f} mos)", fontsize=10.6, fontweight="bold", pad=10)
            ax.set_xlabel("Mean Predicted Survival", fontsize=9.8)
            ax.set_xlim(0.0, 1.03)
            ax.set_ylim(0.0, 1.03)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, axis="both", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

        axes[0].set_ylabel("Observed KM Survival", fontsize=9.8)

        fig.subplots_adjust(top=0.76, bottom=0.14, left=0.06, right=0.98, wspace=0.12)
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.06, 0.89),
            ncol=len(handles),
            frameon=True,
            fontsize=9.0,
            columnspacing=1.4,
        )
        fig.suptitle(
            "Survival Probability Calibration — RSF vs. Gradient Boosting Survival",
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.06,
            ha="left",
            y=0.96,
        )

        return fig


    # Compute both DataFrames once
    rsf_calibration = compute_calibration_df(
        "Random Survival Forest", rsf_predictions, y_tst, evaluation_times
    )
    gbs_calibration = compute_calibration_df(
        "Gradient Boosting Survival", gbs_predictions, y_tst, evaluation_times
    )

    combined_cal_table = pd.concat([rsf_calibration, gbs_calibration], ignore_index=True)

    mo.ui.tabs({
        "Model Comparison": plot_calibration_comparison([rsf_calibration, gbs_calibration]),
        "Random Survival Forest": plot_survival_calibration(rsf_calibration, color=MOCHA["cycle"][0]),
        "Gradient Boosting Survival": plot_survival_calibration(gbs_calibration, color=MOCHA["cycle"][1]),
        "Calibration Table": mo.ui.table(
            combined_cal_table.assign(
                **{
                    c: combined_cal_table[c].round(4)
                    for c in ["predicted_survival", "observed_survival", "ci_low", "ci_high", "abs_error"]
                }
            ),
            selection=None,
        ),
    })
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      - Points close to the diagonal indicate good calibration.
      - Points below the diagonal indicate that the model is overestimating survival probability.
      - Points above the diagonal indicate that the model is underestimating survival probability.

      One caveat: these are grouped Kaplan–Meier calibration estimates, so they are subject to sampling uncertainty.
      They also assume reasonably independent censoring within the probability bins.
      For a more formal calibration study, we could add confidence intervals or bootstrap the calibration curves.
      """)
      ]
    )
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      ### Investigate customer characteristics

      #### Partial Dependence Plots (PDP)
      Permutation importance tells us which characteristics matter, but it does not tell us how they influence predictions.

      For this, let's use Partial Dependence Plots.

      For example, a PDP could help answer questions such as:
      - How does customer tenure influence predicted churn risk?
      - How does monthly charge influence predicted churn risk?
      - Do customers on different contract types exhibit different predicted risk?
      - How does the number of support calls influence predicted risk?
      Scikit-learn defines partial dependence as the average response of a model when the selected feature is varied
      while averaging over the other observed features.
      """)
      ]
    )
    return


@app.cell
def _(MOCHA, X_trn_df, best_gbc_pipe, best_pipe, cats, perm_df, perm_gbc_df):
    def plot_risk_partial_dependence(
        fitted_pipe,
        X_reference: pd.DataFrame,
        features: list[str],
        categorical_features: list[str],
        model_name: str,
        *,
        line_color: str | None = None,
        sample_size: int = 500,
        max_categories: int = 12,
        grid_points: int = 20,
    ) -> plt.Figure:
        """Plot Catppuccin Mocha PDPs (numeric line + IQR/rug; categorical horizontal bars)."""
        c_line = line_color or MOCHA["cycle"][0]  # Blue default
        c_high = MOCHA["cycle"][3]                # Red (above baseline risk)
        c_low = MOCHA["cycle"][2]                 # Green (below baseline risk)

        X_ref = X_reference.sample(
            n=min(sample_size, len(X_reference)),
            random_state=42,
        ).copy()

        # Baseline average predicted risk on unmodified reference sample
        baseline_risk = float(np.mean(fitted_pipe.predict(X_ref)))

        n_features = len(features)
        n_cols = 2
        n_rows = math.ceil(n_features / n_cols)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12.6, 3.85 * n_rows),
            layout="none",
        )
        axes_flat = np.atleast_1d(axes).ravel()

        for i, feature in enumerate(features):
            ax = axes_flat[i]
            is_cat = feature in categorical_features

            if is_cat:
                values = (
                    X_ref[feature]
                    .dropna()
                    .value_counts()
                    .head(max_categories)
                    .index
                    .tolist()
                )
                mean_risks = []
                for value in values:
                    X_mod = X_ref.copy()
                    X_mod[feature] = value
                    mean_risks.append(float(np.mean(fitted_pipe.predict(X_mod))))

                # Sort highest risk at top for instant scanning
                order = np.argsort(mean_risks)
                sorted_vals = [str(values[k]) for k in order]
                sorted_risks = [mean_risks[k] for k in order]
                bar_colors = [
                    c_high if r >= baseline_risk else c_low
                    for r in sorted_risks
                ]

                y_pos = np.arange(len(sorted_vals))
                bars = ax.barh(
                    y_pos,
                    sorted_risks,
                    height=0.58,
                    color=bar_colors,
                    edgecolor=MOCHA["base"],
                    linewidth=0.7,
                    alpha=0.88,
                    zorder=3,
                )

                # Baseline risk vertical reference
                ax.axvline(
                    baseline_risk,
                    color=MOCHA["overlay0"],
                    linestyle="--",
                    linewidth=1.3,
                    zorder=2,
                )

                # Direct value labels placed OUTSIDE the tip of both positive and negative bars
                r_min = min(sorted_risks + [baseline_risk])
                r_max = max(sorted_risks + [baseline_risk])
                span = max(r_max - r_min, 1e-3)
                pad = span * 0.03

                for bar, r_val in zip(bars, sorted_risks):
                    y_mid = bar.get_y() + bar.get_height() / 2
                    if r_val >= 0:
                        ax.text(
                            r_val + pad,
                            y_mid,
                            f"{r_val:+.2f}" if r_min < 0 else f"{r_val:.2f}",
                            va="center",
                            ha="left",
                            color=MOCHA["text"],
                            fontsize=8.5,
                            fontweight="bold",
                        )
                    else:
                        ax.text(
                            r_val - pad,
                            y_mid,
                            f"{r_val:.2f}",
                            va="center",
                            ha="right",
                            color=MOCHA["text"],
                            fontsize=8.5,
                            fontweight="bold",
                        )

                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_vals, fontsize=9.2, color=MOCHA["text"])
                ax.set_xlim(
                    r_min - span * 0.24 if r_min < 0 else max(0.0, r_min - span * 0.24),
                    r_max + span * 0.24,
                )
                ax.grid(axis="y", visible=False)
                ax.grid(axis="x", color=MOCHA["surface0"], linestyle="--", linewidth=0.8)
                ax.set_xlabel("Mean Predicted Risk Score", fontsize=9.3)

            else:
                raw_num = pd.to_numeric(X_ref[feature], errors="coerce").dropna().to_numpy()
                values = np.unique(
                    np.quantile(raw_num, np.linspace(0.05, 0.95, grid_points))
                )
                if pd.api.types.is_integer_dtype(X_reference[feature]):
                    values = np.unique(np.round(values).astype(int))

                mean_risks, q25, q75 = [], [], []
                for value in values:
                    X_mod = X_ref.copy()
                    X_mod[feature] = value
                    preds = np.asarray(fitted_pipe.predict(X_mod), dtype=float)
                    mean_risks.append(float(np.mean(preds)))
                    q25.append(float(np.percentile(preds, 25)))
                    q75.append(float(np.percentile(preds, 75)))

                mean_arr = np.asarray(mean_risks)
                q25_arr = np.asarray(q25)
                q75_arr = np.asarray(q75)

                # IQR band shows heterogeneity across customers
                ax.fill_between(
                    values,
                    q25_arr,
                    q75_arr,
                    color=c_line,
                    alpha=0.14,
                    linewidth=0,
                    label="IQR (25th–75th)",
                    zorder=1,
                )
                ax.axhline(
                    baseline_risk,
                    color=MOCHA["overlay0"],
                    linestyle="--",
                    linewidth=1.2,
                    zorder=2,
                )
                ax.plot(
                    values,
                    mean_arr,
                    color=c_line,
                    linewidth=2.3,
                    marker="o",
                    markersize=4.2,
                    markeredgecolor=MOCHA["base"],
                    markeredgewidth=0.5,
                    label="Mean PDP",
                    zorder=3,
                )

                # Subtle data-density rug along bottom axis (sample capped for crispness)
                y_lo = min(float(q25_arr.min()), baseline_risk)
                y_hi = max(float(q75_arr.max()), baseline_risk)
                y_span = max(y_hi - y_lo, 1e-3)
                rug_bottom = y_lo - y_span * 0.12
                rug_top = rug_bottom + y_span * 0.055
                rug_sample = raw_num if len(raw_num) <= 200 else np.random.default_rng(42).choice(raw_num, 200, replace=False)
                rug_sample = rug_sample[(rug_sample >= values.min()) & (rug_sample <= values.max())]
                ax.vlines(
                    rug_sample,
                    rug_bottom,
                    rug_top,
                    color=MOCHA["subtext0"],
                    alpha=0.35,
                    linewidth=0.7,
                    zorder=2,
                )

                ax.set_ylim(rug_bottom, y_hi + y_span * 0.10)
                ax.set_xlabel(feature, fontsize=9.3)
                ax.set_ylabel("Predicted Risk Score", fontsize=9.3)
                ax.legend(loc="best", fontsize=7.9, frameon=True)

            ax.set_title(feature, fontsize=10.8, fontweight="bold", color=MOCHA["text"], pad=8)

        # Hide unused grid slots (e.g., slot 6 when plotting 5 features)
        for ax in axes_flat[n_features:]:
            ax.set_visible(False)

        # Explicit vertical bands keep suptitle clear of top-row subplot titles
        top_margin = 0.89 if n_rows >= 3 else 0.84
        fig.subplots_adjust(
            top=top_margin,
            bottom=0.07,
            left=0.11,
            right=0.97,
            hspace=0.40,
            wspace=0.28,
        )

        fig.suptitle(
            f"{model_name}: Partial Dependence on Predicted Risk  (Baseline mean = {baseline_risk:.2f}, n = {len(X_ref):,})",
            fontsize=13.5,
            fontweight="bold",
            color=MOCHA["text"],
            x=0.03,
            ha="left",
            y=0.965,
        )

        return fig


    top_rsf_features = perm_df.head(5)["Feature"].tolist()
    top_gbs_features = perm_gbc_df.head(5)["Feature"].tolist()

    mo.ui.tabs({
        "Random Survival Forest": plot_risk_partial_dependence(
            fitted_pipe=best_pipe,
            X_reference=X_trn_df,
            features=top_rsf_features,
            categorical_features=cats,
            model_name="Random Survival Forest",
            line_color=MOCHA["cycle"][0],  # Blue
        ),
        "Gradient Boosting Survival": plot_risk_partial_dependence(
            fitted_pipe=best_gbc_pipe,
            X_reference=X_trn_df,
            features=top_gbs_features,
            categorical_features=cats,
            model_name="Gradient Boosting Survival",
            line_color=MOCHA["cycle"][1],  # Peach
        ),
    })
    return


@app.cell
def _(evaluation_times, y_trn, y_tst):
    # Estimate baseline survival using training data
    km_times, km_survival = kaplan_meier_estimator(
        y_trn["Churn"],
        y_trn["tenure"]
    )

    # Evaluate at the same time points used for RSF and GBS
    km_predictions = evaluate_km_curve(
        km_times,
        km_survival,
        evaluation_times
    )

    # Repeat the same survival prediction for every test customer
    km_predictions = np.tile(
        km_predictions,
        (len(y_tst), 1)
    )

    # Calculate feature-independent Kaplan-Meier IBS
    ibs_km = integrated_brier_score(
        y_trn,
        y_tst,
        km_predictions,
        evaluation_times
    )

    print(f"Kaplan-Meier baseline IBS: {ibs_km:.4f}")
    return


@app.cell
def _(X_trn_df):
    target_columns = {"Churn", "tenure"}

    leaked_columns = (
        target_columns.intersection(X_trn_df.columns)
    )

    print("Potential target leakage:", leaked_columns)

    assert not leaked_columns, (
        "Remove outcome columns from predictor DataFrames."
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
