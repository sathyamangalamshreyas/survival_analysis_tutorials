import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    import gc
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from dataset import generate_hazards
    from hazardous import SurvivalBoost
    from hazardous.metrics import brier_score_survival, integrated_brier_score_survival
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index
    from sklearn.compose import make_column_transformer
    from sklearn.kernel_approximation import Nystroem
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer
    from utils import LifelinesWrapper, SurvivalAnalysisEvaluator


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
    #### Survival Analysis Tutorial Part 1
    """),
        ]
    )
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    In this tutorial we will introduce:
    - What is **right-censored time-to-event** data and why naive regression models fail on such data
    - Unconditional survival analysis with the **Kaplan-Meier estimator**
    - Predictive survival analysis with **Cox Proportional Hazards**, **Survival Forests** and **Gradient Boosted Incidence**
    - How to assess the quality of survival estimators using the **Integrated Brier Score** and **C-index** metrics
    - Measuring the statistical association between input features and survival probabilities using **partial dependence plot** and **permutation feature importance**
    """),
        ]
    )
    return


@app.cell
def _():
    img_path = mo.notebook_dir().parent / "assets" / "right_censored_data.png"
    return (img_path,)


@app.cell
def _(img_path):
    mo.vstack(
      [
        mo.md(
          rf"""
        #### 1. **What is right-censored time-to-event data?**
        ##### **1.1. Censoring**

        Survival analysis is a *time-to-event regression* problem, with *censored* data. We call *censored all individuals that didn't experience the event during the range of the observation window*.
        In our setting, we're mostly interested in *right-censored data*, meaning we that the event of interest did not occur before the end of the observation period (typically the time of collection of the dataset):
        {mo.image(img_path, width=800)}
        Image credit: lifelines

        *Example lifetimes of individuals. We only observe up to time 10, but the blue individuals have not died yet (i.e. they are censored)*

        Individuals can join the study at the same or different times, and the study may or may not be ended by the time of observation.

        Survival analysis techniques have wide applications:

        - In the medical landscape, events can consist in patients dying of cancer, or on the contrary recovering from some disease
        - In predictive maintenance, events can consist in machine failure
        - In insurance, we are interesting in modeling the time to next claim for a portfolio of insurance contracts
        - In marketing, we can consider user churning as events, or we could focus on users becoming premium (members that choose to pay a subscription after having used the free version of service for a while)
        - Economists may be interested in modeling the time for unemployed people to find a new job

        As we will see, for all those applications, it is not possible to directly train a machine learning-based regression model on such a right-censored time-to-event target since we only have a lower bound on the true time to event for some data points. Naively removing such points from the dataset would cause the model predictions to be biased.

        #### **1.2. Our target y**

        For each individual $i \\in [1, N]$, our survival analysis target $y_i$ is comprised of two elements:
        - The event indicator $\\delta_i \\in \\{{0, 1\\}}$, where $0$ marks censoring and $1$ is indicative that the event of interest has actually happened before the end of the observation window
        - The censored time-to-event $d_i = \\min(t_i, c_i) > 0$, that is the minimum between the date of the experienced event $t_i$ and the censoring date $c_i$. In a real-world setting, we don't have direct access to $t_i$ when $\\delta_i = 0$. We can only record $d_i$

      """)
      ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            #### Import Data
    """),
        ]
    )
    return


@app.cell
def _():
    file = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "truck_failure_10k_any_event.parquet"
    )
    return (file,)


@app.cell
def _(file):

    truck_failure_events = pd.read_parquet(file)

    truck_failure_events.head().round(3)
    return (truck_failure_events,)


@app.cell
def _(truck_failure_events):
    print(truck_failure_events.shape)
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    In this example, we study the accident of truck-driver pairs. Censored pairs (when event is 0 or False) haven't had a mechanical failure or an accident during the study.
    #### **1.3. Why is it a problem to train time-to-event regression models?**

    Without survival analysis, we have two naive options to deal with right-censored time to event data:
    - We ignore censored data points from the dataset, only keep events that happened and perform naive regression on them
    - We consider that all censored events happen at the end of our observation window

    Both approaches are wrong and lead to biased results.

    Let's compute the average and median time to event using either of those naive approaches on our truck failure dataset. We will compare them to the mean of the ground-truth event time **$T$**, that we would obtained with an infinite observation window.

    Note that we have access to the random variable **$T$** because we generated this synthetic dataset. With real-world data, you only have access to
    **$Y$** = min(**$T$**, **$C$**), where **$C$** is a random variable representing the censoring time.
    """),
        ]
    )
    return


@app.cell
def _(truck_failure_events):
    naive_stats_1 = truck_failure_events.query("event == True")["duration"].apply(
        ["mean", "median"]
    )

    print(
        f"Biased method 1 (removing censored points):\n"
        f"mean: {naive_stats_1['mean']:.1f} days, "
        f"median: {naive_stats_1['median']:.1f} days"
    )
    return


@app.cell
def _(truck_failure_events):
    max_duration = truck_failure_events["duration"].max()
    naive_stats_2 = pd.Series(
        np.where(
            truck_failure_events["event"],
            truck_failure_events["duration"],
            max_duration,
        )
    ).apply(["mean", "median"])

    print(
        f"Biased method 2 (censored events moved to the end of the window):\n"
        f"mean: {naive_stats_2['mean']:.1f} days, "
        f"meidan: {naive_stats_2['median']:.1f} days"
    )
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    In our case, the **data comes from a simple truck fleet simulator** and we have **access to the uncensored times** (we can wait as long as we want to extend the observation period as needed to have all trucks fail).

    Let's look at the **true mean and median time-to-failure**:
    """),
        ]
    )
    return


@app.cell
def _():
    truck_failure_events_uncensored = pd.read_parquet(
        "../data/truck_failure_10k_any_event_uncensored.parquet"
    )
    return (truck_failure_events_uncensored,)


@app.cell
def _(truck_failure_events_uncensored):
    truck_failure_events_uncensored.head().round(3)
    return


@app.cell
def _(truck_failure_events_uncensored):
    true_stats = truck_failure_events_uncensored["duration"].apply(["mean", "median"])

    print(
        f"Ground Truth (from the simulator):\n"
        f"mean: {true_stats['mean']:.1f} days, "
        f"median: {true_stats['median']:.1f} days"
    )
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""We see that **neither of the naive ways to handle censoring gives a good estimate of the true mean or median time to event**.
    If we have access to covariates $X$ (also known as input features in machine learning), a regression method would try to estimate $\mathbb{E}[T|X]$, where $X$ are our covariates, but we only have access to $Y = \min(T, C)$ where $T$ is the true time to failure and $C$ is the censoring duration. Fitting a **conditional regression model on right-censored data** would also require a special treatment because either of the **naive preprocessing** presented above would introduce a **significant bias in the predictions**.

    Here is structured outline of the estimators we will introduce in this tutorial:

    | | Descriptive / unconditional: only `y`, no `X` | Predictive / conditional: `y` given `X` |
    | :--- | :--- | :--- |
    | Survival Analysis (1 event type) | Kaplan-Meier | Cox PH, Survival Forests, Gradient Boosting Incidence |
    | Competing Risks Analysis (k event types) | Aalen-Johansen | Gradient Boosting Incidence |
    """)
      ]
    )
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
      ### 2. Unconditional survival analysis with Kaplan-Meier
      We now introduce the survival analysis approach to the problem of estimating the time-to-event from censored data. For now, we ignore any information from $X$ and focus on $y$ only.

      Here our quantity of interest is the survival probability:

      $$S(t) = P(T > t)$$

      This represents the probability that an event doesn't occur at or before some given time $t$, i.e. that it happens at some time $T > t$.

      The most commonly used method to estimate this function is the **Kaplan-Meier** estimator. It gives us an **unbiased estimate of the survival probability**. It can be computed as follows:

      $$\hat{S}(t) = \prod_{i: t_i \le t} \left(1 - \frac{d_i}{n_i}\right)$$

      Where:

      - $t_i$ is the time of event for individual $i$ that experienced the event,
      - $d_i$ is the number of individuals having experienced the event at $t_i$,
      - $n_i$ are the remaining individuals at risk at $t_i$.

      Note that **individuals that were censored before $t_i$ are no longer considered at risk at $t_i$**.

      Contrary to machine learning regressors, this estimator is **unconditional**: it only extracts information from $y$ only, and cannot model information about each individual typically provided in a feature matrix $X$.

      In a real-world application, we aim at estimating $\mathbb{E}[T]$ or $Q_{50\%}[T]$. The latter quantity represents the median survival duration i.e. the duration before 50% of our population at risk experiment the event.

      We can also be interested in estimating the survival probability after some reference time $P(T > t_{\text{ref}})$, e.g. a random clinical trial estimating the capacity of a drug to improve the survival probability after 6 months.
      """)

      ]
    )
    return


@app.cell
def _(truck_failure_events):
    km = KaplanMeierFitter().fit(
        durations=truck_failure_events["duration"],
        event_observed=truck_failure_events["event"],
    )
    return (km,)


@app.cell
def _(km):
    survival_probabilities = km.survival_function_.reset_index()
    survival_probabilities.head().round(6)
    return (survival_probabilities,)


@app.cell
def _(survival_probabilities):
    sns.set_style("darkgrid")

    fig, ax = plt.subplots()
    ax.plot(
        survival_probabilities["timeline"],
        survival_probabilities["KM_estimate"],
    )
    ax.axhline(0.50, linestyle="--", color="red", label="median")
    ax.set(
        title="Kaplan-Meier survival probabilities",
        xlabel="time (days)",
    )
    return


@app.cell
def _(km):
    print(f"{round(km.median_survival_time_, 3)}")
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
        We can read the median time to event directly from this curve: it is the time at the intersection of the estimate of the survival curve with the horizontal line for a 50% failure probility.

        Since we have censored data, $\hat{S}(t)$ doesn't reach 0 within our observation window.
        We would need to extend the observation window to estimate the survival function beyond this limit. **Kaplan-Meier does not attempt the extrapolate beyond the last observed event**.

        Here is the **true median survival time from the same data
        without any censoring** (generally not avaible in a real life setting).
    """)

      ]
    )
    return


@app.cell
def _(truck_failure_events_uncensored):
    print(f"{truck_failure_events_uncensored['duration'].median().round(decimals=3)}")
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    This empirically confirms that the median survival time estimated by post-processing the KM estimate of the survival curve is a much better way to handle censored data than any the two naive
    approaches we considered in the beginning of this notebook.
    """),
        ]
    )
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
    #### Mathematical Break
    We now introduce some quantities which are going to be at the core of many survival analysis models and Kaplan-Meier in particular.

    The most important concept is the hazard rate $\lambda(t)$. This quantity represents the "speed of failure" or **the probability that an event occurs in the next $dt$, given that it hasn't occured yet**. This can be written as:

    $$\begin{align}
    \lambda(t) &= \lim_{dt \to 0} \frac{P(t \le T < t + dt \mid (T \ge t))}{dt} \tag{1} \\
    &= \lim_{dt \to 0} \frac{P(t \le T < t + dt)}{dt \, S(t)} \tag{2} \\
    &= \frac{f(t)}{S(t)} \tag{3}
    \end{align}$$

    where $f(t)$ represents the event density function, independently of wheter the event has happened before or not.

    If we integrate $f(t)$, we get the cumulative incidence function (CIF) $F(t) = P(T < t)$, which is the complement of the survival function $S(t)$:

    $$F(t) = 1 - S(t) = \int_{0}^{t} f(u) \, du$$

    Most of the time we do not attempt to evaluate $f(t)$. Instead we usually define the cumulative hazard function by integrating the hazard function:

    $$\Lambda(t) = \int_{0}^{t} \lambda(u) \, du$$

    It can be shown that the survival function (and therefore the cumulative incidence function) can be computed as:

    $$\begin{aligned}
    S(t) &= e^{-\Lambda(t)} \\
    F(t) &= 1 - e^{-\Lambda(t)}
    \end{aligned}$$

    and if we have an estimate of $S(t)$ we can derive estimates of the cumulative hazard and instantenous hazard functions as:

    $$\begin{aligned}
    \Lambda(t) &= -\log(S(t)) \\
    \lambda(t) &= -\frac{S'(t)}{S(t)}
    \end{aligned}$$

    In practice, estimating the hazard function from a finite sample estimate of the survival curve can be quite challenging (from a numerical point of view). But the converse often works well.

    Since our dataset was sampled from known hazard functions (one per truck), we can compute the theoretical survival curve by integrating over the time and taking the exponential of the negative. Let's give this a try:
    """)

      ]
    )
    return


@app.cell
def _(survival_probabilities):
    times = survival_probabilities["timeline"].values
    km_estimate = survival_probabilities["KM_estimate"].values
    return km_estimate, times


@app.cell
def _():
    theoretical_hazards = generate_hazards()
    return (theoretical_hazards,)


@app.cell
def _(km_estimate, theoretical_hazards, times):
    theoritical_cumulative_hazards = theoretical_hazards.cumsum(axis=-1)
    mean_theoritical_survival_functions = np.exp(-theoritical_cumulative_hazards).mean(
        axis=0
    )
    n_time_steps = mean_theoritical_survival_functions.shape[0]

    fig1, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(times, km_estimate, label="Kaplan-Meier")
    ax1.plot(
        np.arange(n_time_steps),
        mean_theoritical_survival_functions,
        linestyle="--",
        label="Theoritical",
    )
    ax1.set(title="Mean Survival Curve", xlabel="Time (days)")
    ax1.legend()
    plt.show()
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    We observe that **Kaplan-Meier is an unbiased estimator of the survival curve**
    defined by the true hazard functions.

    However we observe that then **KM estimate is no longer defined after the time of the last**
    observed failure (day 2000 in our case).
    In this dataset, all events are censored past that date: as a result **the KM survival curve does not reach zero** even when the true curve does.
    Therefore, it is **not possible to compute the mean survival time from the KM-estimate** alone.
    One would need to make some further assumptions to extrapolate it if necessary.

    Furthermore, not all data generating process necessarily need to reach the 0.0 probability. For instance, survival analysis could be used to model a "time to next snow event" in different regions of the world. We can anticipate that it will never snow in some regions of the world in the foreseeable future.
    """),
        ]
    )
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    #### Kaplan-Meier on subgroups: stratification on columns of **X**
    We can enrich our analysis by introducing covariates, that are statistically associated to the events and durations.
    """),
        ]
    )
    return


@app.cell
def _():
    truck_failure_features = pd.read_parquet(
        "../data/truck_failure_10k_features.parquet"
    )

    truck_failure_features.head().round(3)
    return (truck_failure_features,)


@app.cell
def _(truck_failure_events, truck_failure_features):
    truck_failure_features_and_events = pd.concat(
        objs=[truck_failure_features, truck_failure_events], axis=1
    )
    return (truck_failure_features_and_events,)


@app.cell
def _(truck_failure_features_and_events):
    truck_failure_features_and_events.head().round(3)
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    Let's use Kaplan Meier to get a sense of the impact of the **brand**, by stratifying on this variable.
    """),
        ]
    )
    return


@app.function
def plot_km_curves_by_brand(df):
    """Filter by brand and plot Kaplan-Meier curves"""
    brands = df["brand"].unique()
    medians = {}

    fig, ax = plt.subplots()

    for brand in brands:
        df_brand = df.loc[df["brand"] == brand]
        # Alternatively
        # df_brand = df.query("brand == @brand")
        km = KaplanMeierFitter()
        km.fit(
            durations=df_brand["duration"],
            event_observed=df_brand["event"],
        )

        median = km.median_survival_time_
        medians[brand] = float(median) if np.isfinite(median) else np.inf

        km.plot(ax=ax, label=brand)

    ax.legend()
    ax.set_ylim(-0.01, 1.01)
    ax.set_title("Survival curves by brand")

    return fig, medians


@app.cell
def _(truck_failure_features_and_events):
    fig2, medians_b = plot_km_curves_by_brand(truck_failure_features_and_events)
    summary = ", ".join(f"{k}: {v:.3f}" for k, v in medians_b.items())

    mo.vstack(
        [
            mo.mpl.interactive(fig2),
            mo.md(f"**Median survial:** {summary}"),
        ]
    )
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    We can observe that drivers of "Cheapz" trucks seem to experiment a higher number of failures in the early days but then the cumulative number of failures for each group seem to become comparable.

    The stratified KM method is nice to compare two groups but quickly becomes impracticable as the number of covariate groups grow. We need estimator that can handle covariates.

    Let's now attempt to quantify how a survival curve estimated on a training set performs on a test set.
    """),
        ]
    )
    return


@app.cell
def _():
    img_path_2 = (
        mo.notebook_dir().parent / "assets" / "survival_model_eval_briar_score.png"
    )
    return (img_path_2,)


@app.cell
def _(img_path_2):
    mo.vstack(
      [
          mo.md(f"""
      The Brier score and the C-index are measures that **assess the quality of a predicted survival curve** on a finite data sample.

      - **The Brier score is a proper scoring rule**, meaning that an estimate of the survival curve has minimal Brier score if and only if it matches the true survival probabilities induced by the underlying data generating process. In that respect the **Brier score** assesses both the **calibration** and the **ranking power** of a survival probability estimator.
      - On the other hand, the **C-index** only assesses the **ranking power**: it is invariant to a monotonic transform of the survival probabilities. It only focus on the ability of a predictive survival model to identify which individual is likely to fail first out of any pair of two individuals.

      It is comprised between 0 and 1 (lower is better). It answers the question "how close to the real probabilities are our estimates?".

      Mathematical formulation

      $$\\mathrm{{BS}}^c(t) = \\frac{{1}}{{n}} \\sum_{{i=1}}^{{n}} I(d_i \\le t \\land \\delta_i = 1) \\frac{{(0 - \\hat{{S}}(t \\mid \\mathbf{{x}}_i))^2}}{{\\hat{{G}}(d_i)}} + I(d_i > t) \\frac{{(1 - \\hat{{S}}(t \\mid \\mathbf{{x}}_i))^2}}{{\\hat{{G}}(t)}}$$

      In the survival analysis context, the Brier Score can be seen as the Mean Squared Error (MSE) between our probability $\\hat{{S}}(t)$ and our target label $\\delta_i \\in \\{{0, 1\\}}$, weighted by the inverse probability of censoring $\\frac{{1}}{{\\hat{{G}}(t)}}$. In practice we estimate $\\hat{{G}}(t)$ using a variant of the Kaplan-Estimator with swapped event indicator.

      - When no event or censoring has happened at $t$ yet, i.e. $I(d_i > t)$, we penalize a low probability of survival with $(1 - \\hat{{S}}(t \\mid \\mathbf{{x}}_i))^2$.
      - Conversely, when an individual has experienced an event before $t$, i.e. $I(d_i \\le t \\land \\delta_i = 1)$, we penalize a high probability of survival with $(0 - \\hat{{S}}(t \\mid \\mathbf{{x}}_i))^2$.
      {mo.image(img_path_2, width=800)}

      Let's put this in practice. We first perform a train test split so as to fit the estimator on a traing sample and
      compute the performance metrics on a held-out test sample.
      We ensure that all the test data points lie well within the time range observed in
      the training set.
      """)

      ]
    )
    return


@app.function
def train_test_split_within(X, y, idx, **kwargs):
    """
    Split features, survival targets, and indices, ensuring test durations
    do not exceed the maximum observed duration in the training set.
    """
    # Stratify on event indicator unless the caller already specified stratify
    kwargs.setdefault("stratify", y["event"])

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, idx, **kwargs
    )

    mask_duration_inliers = y_test["duration"] < y_train["duration"].max()
    X_test = X_test.loc[mask_duration_inliers]
    y_test = y_test.loc[mask_duration_inliers]
    idx_test = idx_test[mask_duration_inliers]

    return X_train, X_test, y_train, y_test, idx_train, idx_test


@app.cell
def _(truck_failure_events, truck_failure_features):
    X = truck_failure_features
    y = truck_failure_events
    return X, y


@app.cell
def _(X, y):
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split_within(
        X, y, np.arange(len(X)), test_size=0.2, random_state=42
    )

    print(f"Train rows: {len(X_train)}, events: {y_train['event'].sum()}")
    print(f"Test rows:  {len(X_test)}, events: {y_test['event'].sum()}")
    return X_test, X_train, idx_test, y_test, y_train


@app.cell
def _(y_train):
    km_split = KaplanMeierFitter().fit(
        durations=y_train["duration"], event_observed=y_train["event"]
    )
    return (km_split,)


@app.cell
def _(km_split):
    round(km_split.survival_function_, 3)[:5]
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    The *timeline* are ordered event (or censoring) times actually observed on the training set. To be able to compare that curve with curves computed on another time grid, we can use the *km.predict* method,
    that performs a step-wise constant interpolation.
    """),
        ]
    )
    return


@app.cell
def _(y_test):
    def make_test_time_grid(y_train, n_steps=300):
        """Bound times to the range of duration"""
        # Some survival moedls can fail to predict near the boundary
        # of the range of the durations observed on the training set
        observed_duration = y_test.loc[y_test["event"] > 0]["duration"]

        # trim 1% of the span, 0.5% on each end:
        span = observed_duration.max() - observed_duration.min()
        start = observed_duration.min() + 0.005 * span
        stop = observed_duration.max() - 0.005 * span
        return np.linspace(start, stop, num=n_steps)

    return (make_test_time_grid,)


@app.cell
def _(make_test_time_grid, y_train):
    time_grid = make_test_time_grid(y_train)

    print(time_grid.shape)
    return (time_grid,)


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    Kaplan-Meier is a constant predictor: it always estimates the mean survival curve for all individual in the (training) dataset:
    the estimated survival curve does not depend on features values of the X_train or X_test matrices.

    To be able to compare the Kaplan-Meier estimator with conditional estimators who estimate indivudual survival curves for each row in X_train or X_test we treat KM as a constant predictor that always
    output the same survival curve as many times as there are rows in X_test:
    """),
        ]
    )
    return


@app.cell
def _(X_test, km_split, time_grid):
    km_curve = km_split.predict(time_grid)
    y_pred_km_test = np.vstack([km_curve] * X_test.shape[0])

    print(y_pred_km_test.shape)
    return km_curve, y_pred_km_test


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    We can now compute one value of the Brier score for each time horizon in the test time grid using
    the values in *y_test* as ground truth targets using
    """),
        ]
    )
    return


@app.cell
def _(time_grid, y_pred_km_test, y_test, y_train):
    km_brier_scores = brier_score_survival(y_train, y_test, y_pred_km_test, time_grid)
    return (km_brier_scores,)


@app.cell
def _(km_brier_scores, time_grid):
    fig3, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(time_grid, km_brier_scores, label="KM on test data")
    ax2.set(
        title="Time-varying Brier score of Kaplan-Meier estimation (lower is better)",
        xlabel="time (days)",
    )
    ax2.legend()
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
    We observed that the "prediction error" is largest for time
    horizons between 200 and 1500 days after the beginning of the observation period.

    Additionally, we compute the Integrated Brier Score (IBS) which we will use to summarize the Brier score curve and compare the quality of different estimators of the survival curve on the same test set:

    $$\mathrm{IBS} = \frac{1}{t_{\max} - t_{\min}} \int_{t_{\min}}^{t_{\max}} \mathrm{BS}(t)\,dt$$
    """)
      ]
    )
    return


@app.cell
def _(time_grid, y_pred_km_test, y_test, y_train):
    km_ibs_test = integrated_brier_score_survival(
        y_train,
        y_test,
        y_pred_km_test,
        time_grid,
    )

    print(f"IBS of Kaplan-Meier estimator on test set: {km_ibs_test:.3f}")
    return


@app.cell
def _():
    mo.vstack(
        [
            mo.md(r"""
    Since the KM estimator always predicts the same constant survival curve for any samples in X_train or X_test, it's quite a limited model: it cannot rank individual by estimated median time to event for instance. Still, it's an interesting baseline because it's well calibrated among all the constant survival curve predictors.

    For instance we could compare to a model that would predict a linear decrease of the survival probability over time and measure the IBS on the same test data. The KM-survival curve is hopefully better than such a dummy predictor:
    """),
        ]
    )
    return


@app.cell
def _(time_grid, y_test, y_train):
    linear_survival_curve = np.linspace(1.0, 0.0, time_grid.shape[0])
    constant_linear_survival_curves = np.array([
      linear_survival_curve] * y_test.shape[0])

    linear_survival_ibs_test = integrated_brier_score_survival(
      y_train,
      y_test,
      constant_linear_survival_curves,
      time_grid,
    )

    print(f"IBS of linear survival estimator on test set: {linear_survival_ibs_test:.3f}")
    return constant_linear_survival_curves, linear_survival_curve


@app.cell
def _(km_curve, linear_survival_curve, time_grid):
    _ = plt.plot(time_grid, linear_survival_curve, label="linear_survival_curve")
    _ = plt.plot(time_grid, km_curve, label="km_curve")

    plt.legend()
    plt.show()
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
    Finally, let's also **introduce the concordance index (C-index)**. This metric evaluates the ranking (or discriminative) power of a model by comparing pairs of individuals having experienced the event. The C-index of a pair $(i, j)$ is maximized when individual $i$ has experienced the event before $j$ and the estimated risk of $i$ is higher than the one of $j$.

    This metric is also comprised between 0 and 1 (higher is better), 0.5 corresponds to a random prediction.

    Mathematical formulation

    $$\mathrm{C}_{\text{index}} = \frac{\sum_{i,j} I(d_i < d_j \land \delta_i = 1 \land \mu_i < \mu_j)}{\sum_{i,j} I(d_i < d_j \land \delta_i = 1)}$$

    Let's introduce the cumulative hazards $\Lambda(t)$, which is the negative log of the survival function $S(t)$:

    $$S(t) = \exp(-\Lambda(t)) = \exp\left(-\int_0^t \lambda(u)\,du\right)$$

    Therefore:

    $$\Lambda(t) = -\log(S(t))$$

    Finally, the risk $\mu_i$ is obtained by summing over the entire cumulative hazard:

    $$\mu_i = \int_{t_{\min}}^{t_{\max}} \Lambda(t, x_i)\,dt = \int_{t_{\min}}^{t_{\max}} -\log(S(t, x_i))\,dt$$

    To compute the C-index of our Kaplan Meier estimates, we assign every individual with the same survival probabilities given by the Kaplan Meier.
    """)
      ]
    )
    return


@app.function
def survival_to_risk_estimate(survival_probs_matrix):
  return -np.log(survival_probs_matrix + 1e-8).sum(axis=1)


@app.cell
def _(y_pred_km_test, y_test):
    ci = concordance_index(
      event_times=y_test["duration"],
      event_observed=y_test["event"],
      predicted_scores=survival_to_risk_estimate(y_pred_km_test),
    )

    print(ci)
    return


@app.cell
def _(
    constant_linear_survival_curves,
    time_grid,
    y_pred_km_test,
    y_test,
    y_train,
):
    evaluator = SurvivalAnalysisEvaluator(y_train, y_test, time_grid)
    evaluator.add_model("Constant linear", constant_linear_survival_curves)
    evaluator.add_model("Kaplan-Meier", y_pred_km_test)

    axp = evaluator.plot()
    metrics = evaluator.metrics_table()

    mo.vstack([
      mo.mpl.interactive(axp),
      metrics,
    ])
    return (evaluator,)


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
    Next, we'll study how to fit survival models that make predictions that depend on the covariates $X$.

    ## 4. Predictive survival analysis

    ### Cox Proportional Hazards

    The Cox PH model is the most popular way of dealing with covariates $X$ in survival analysis. It computes a log-linear regression on the target $Y = \min(T, C)$, and consists in a baseline term $\lambda_0(t)$ and a covariate term with weights $\beta$.

    $$\lambda(t, x_i) = \lambda_0(t) \exp(x_i^\top \beta)$$

    Note that only the baseline depends on the time $t$, but we can extend Cox PH to time-dependent covariate $x_i(t)$ and time-dependent weights $\beta(t)$. We won't cover these extensions in this tutorial.

    This methods is called *proportional* hazards, since for two different covariate vectors $x_i$ and $x_j$, their ratio is:

    $$\frac{\lambda(t, x_i)}{\lambda(t, x_j)} = \frac{\lambda_0(t) e^{x_i^\top \beta}}{\lambda_0(t) e^{x_j^\top \beta}} = \frac{e^{x_i^\top \beta}}{e^{x_j^\top \beta}}$$

    This ratio is not dependent on time, and therefore the hazards are proportional.

    Let's run it on our truck-driver dataset using the implementation of `lifelines`. This models requires preprocessing of the categorical features using One-Hot encoding. Let's use the `scikit-learn` column-transformer to combine the various components of the model as a pipeline:
    """)

      ]
    )
    return


@app.cell
def _(X_train):
    X_train.head()
    return


@app.cell
def _():
    simple_preprocessor = make_column_transformer(
      (OneHotEncoder(sparse_output=False), ["brand", "truck_model"]),
      remainder="passthrough",
      verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return (simple_preprocessor,)


@app.cell
def _(X_train, simple_preprocessor):
    simple_preprocessor.fit_transform(X_train)[:5]
    return


@app.cell
def _(X_train, simple_preprocessor, y_train):
    cox_estimator = LifelinesWrapper(CoxPHFitter(penalizer=1e-4))

    cox_ph = make_pipeline(
      simple_preprocessor,
      cox_estimator,
    )
    cox_ph.fit(X_train, y_train)
    return (cox_ph,)


@app.cell
def _(X_test, cox_ph, time_grid):
    cox_ph_survival_probas = cox_ph.predict_survival_function(X_test, times=time_grid)

    print(cox_ph_survival_probas.shape)
    return (cox_ph_survival_probas,)


@app.cell
def _(cox_ph_survival_probas, time_grid):
    figcp, axcp = plt.subplots()
    for idx, cox_ph_survival_proba in enumerate(cox_ph_survival_probas[:5]):
      axcp.plot(time_grid, cox_ph_survival_proba, label=idx)
    axcp.set(
      title=r"Survival probabilities $\hat{S(t)}$ of Cox PH",
      xlabel="time (days)",
      ylabel="S(t)",
    )
    axcp.legend()
    figcp
    return


@app.cell
def _():
    mo.vstack(
      [
      mo.md(r"""
      Those estimated survival
      curves are predicted for the following test datapoints:
      """
        )
      ]
    )
    return


@app.cell
def _(X_test):
    X_test.head(5).reset_index(drop=True)
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""

        We see that predicted survival functions can vary significantly for different test samples.

        There are two ways to read this plot:

        First we could consider our **predictive survival analysis model as a probabilistic regressor**: if we want to consider a
        **specific probability of survival, say 50%**, we can mentally draw an horizontal line at 0.5, and see that:
        - test data point #0 has an estimated median survival time around 300 days,
        - test data point #1 has an estimated median survival time around 800 days,
        - test data point #2 has an estimated median survival time around 450 days...

        Secondly we could also consider our **predictive survival analysis model as a probabilistic binary classifier**:
        if we **consider a specific time horizon, say 1000 days**, we can see that:
        - test data point #0 has less than a 20% chance to remain event-free at day 1000,
        - test date point #3 has around a 50% chance to remain event-free at day 1000...

        Let's try to get some intuition about the features importance from the first
        5 truck-driver pairs and their survival probabilities.
        """
        )

      ]
    )
    return


@app.cell
def _(cox_ph):
    features = (
      pd.DataFrame(
        dict(
          coef = cox_ph[-1].coef_,
          covariate = cox_ph[0].get_feature_names_out(),
        )
      ).sort_values("coef")
    )

    features
    return (features,)


@app.cell
def _(features):
    axf = sns.barplot(features, y="covariate", x="coef", orient="h", hue="covariate", legend=False)
    axf.set_title(r"Cox PH feature importance of $\lambda(t)$")
    return


@app.cell
def _(cox_ph_survival_probas, evaluator):
    evaluator("Cox PH", cox_ph_survival_probas)
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
        So, the Cox Proportional Hazard model fitted in a simple pipeline, with one-hot encoded categorical variables and raw numerical variables, seems
        significantly better than our unconditional baseline.

        Let's define a more expressive polynomial feature engineering
        pipeline for a Cox PH model that:
        - encodes categorical variables using the OneHotEncoder as previously;
        - transforms numerical features with SplineTransformer() (using the default parameters);
        - transforms the result of the encoded categorical variables and spline-transformed numerical variables. Let's use a degree 2 polynomial kernel approximation using the Nystroem() method (e.g. Nystroem(kernel="poly", degree=2, n_components=300)
        """
        )
      ]
    )
    return


@app.cell
def _(X):
    X.columns
    return


@app.cell
def _(X_test, X_train, evaluator, time_grid, y_train):
    spline_preprocessor = make_column_transformer(
      (OneHotEncoder(), ["brand", "truck_model"]),
      (SplineTransformer(), ["driver_skill", "usage_rate"]),
      verbose_feature_names_out=False,
    )

    poly_cox_ph = make_pipeline(
      spline_preprocessor,
      Nystroem(kernel="poly", degree=2, n_components=300),
      LifelinesWrapper(CoxPHFitter(penalizer=1e-4)),
    )

    poly_cox_ph.fit(X_train, y_train)
    poly_cox_ph_survival_probas = poly_cox_ph.predict_survival_function(X_test,
    times=time_grid)

    evaluator('Polynomial Cox PH', poly_cox_ph_survival_probas)
    return (spline_preprocessor,)


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""

        #### Gradient Boosting Incidence

        We now introduce a novel survival estimator named Gradient Boosting Incidence.
        This estimator is based on the HistGradientBoostingClassifier of scikit-learn
        under the hood. It is named Incidence because it has the capability to estimate
        cause-specific Cumulative Incidence Functions in a competing risks setting by minimizing a cause specific IBS objective function.
        """
        )
      ]
    )
    return


@app.cell
def _(X_train, simple_preprocessor, y_train):
    gb_incidence = make_pipeline(
      simple_preprocessor,
      SurvivalBoost(n_iter=100, max_leaf_nodes=5, learning_rate=0.1),
    )
    gb_incidence.fit(X_train, y_train)
    return (gb_incidence,)


@app.cell
def _(X_test, gb_incidence, time_grid):
    gb_incidence_survival_probas = gb_incidence.predict_survival_function(X_test, times=time_grid)
    return (gb_incidence_survival_probas,)


@app.cell
def _(gb_incidence_survival_probas, time_grid):
    figgb, axgb = plt.subplots()
    for idxg, gb_incidence_survival_proba in enumerate(gb_incidence_survival_probas[:5]):
      axgb.plot(time_grid, gb_incidence_survival_proba, label=idxg)
    axgb.set(
      title=r"Survival probabilities $\hat{S}(t)$ of Gradient Boosting Incidence",
      xlabel="time (days)",
      ylabel="S(t)",
    )
    axgb.legend()
    figgb
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""
        Indeed we observe that the shapes of the curves can vary more than for the Cox-PH model which
        is more constrained. Let's see if this flexibility makes it a better predictive
        model on aggregate on the test set:
        """)
      ]
    )
    return


@app.cell
def _(evaluator, gb_incidence_survival_probas):
    evaluator("Gradient Boosting Incidence", gb_incidence_survival_probas)
    return


@app.cell
def _(X_train):
    print(X_train.shape)
    return


@app.cell
def _():
    mo.vstack(
      [
        mo.md(r"""

        The ranking power doesn't significantly improve upon the Cox PH model.
        However, Gradient Boosting Incidence model is often better than Cox PH but
        significantly faster to train and requires few feature engineering.

        Let's try to improve the performance of the models that train fast on a larger dataset.
        As the truck_failure_100k dataset is a superset of the truck_failure_10k dataset,
        we reuse the sample test sampples to simplify model evaluation:
        """)
      ]
    )
    return


@app.cell
def _():
    # Import 100k data
    truck_failure_100k_any_event = pd.read_parquet(
      "../data/truck_failure_100k_any_event.parquet"
    )

    truck_failure_100k_features = pd.read_parquet(
      "../data/truck_failure_100k_features.parquet"
    )
    return truck_failure_100k_any_event, truck_failure_100k_features


@app.cell
def _(
    idx_test,
    time_grid,
    truck_failure_100k_any_event,
    truck_failure_100k_features,
    y_test,
):
    train_large_mask = np.full(
      shape=truck_failure_100k_any_event.shape[0],
      fill_value=True,
    )

    train_large_mask[idx_test] = False

    X_train_large = truck_failure_100k_features[train_large_mask]
    y_train_large = truck_failure_100k_any_event[train_large_mask]

    large_model_evaluator = SurvivalAnalysisEvaluator(
      y_train_large,
      y_test,
      time_grid,
    )
    return (
        X_train_large,
        large_model_evaluator,
        train_large_mask,
        y_train_large,
    )


@app.cell
def _(
    train_large_mask,
    truck_failure_100k_any_event,
    truck_failure_100k_features,
):
    del truck_failure_100k_any_event, truck_failure_100k_features, train_large_mask
    gc.collect()
    return


@app.cell
def _(X_train_large):
    print(X_train_large.shape)
    return


@app.cell
def _(contextmanager, time):
    # Define the timer helper
    @contextmanager
    def timer(label="Cell"):
      start = time.perf_counter()
      yield
      print(f"{label} took: {time.perf_counter() - start:.4f}s")

    return (timer,)


@app.cell
def _(
    X_test,
    X_train_large,
    large_model_evaluator,
    spline_preprocessor,
    time_grid,
    timer,
    y_train_large,
):
    poly_cox_ph_large_survival_probas = None

    with timer("100k Poly Cox PH"):
      poly_cox_ph_large = make_pipeline(
      spline_preprocessor,
      Nystroem(kernel="poly", degree=2, n_components=300),
      LifelinesWrapper(CoxPHFitter(penalizer=1e-4)),
    )

      poly_cox_ph_large.fit(X_train_large, y_train_large)
      poly_cox_ph_large_survival_probas = poly_cox_ph_large.predict_survival_function(X_test, times=time_grid)

      large_model_evaluator("Polynomial Cox PH (larger training set)", poly_cox_ph_large_survival_probas)
    return


@app.cell
def _(
    X_test,
    X_train_large,
    large_model_evaluator,
    simple_preprocessor,
    time_grid,
    y_train_large,
):
    gb_incidence_large = make_pipeline(
      simple_preprocessor,
      SurvivalBoost(max_leaf_nodes=31, learning_rate=0.1, n_iter=100),
    )

    gb_incidence_large.fit(X_train_large, y_train_large)
    gb_incidence_large_survival_probas = gb_incidence_large.predict_survival_function(X_test, times=time_grid)

    large_model_evaluator("Gradient Boosting Incidence (larger training set)", gb_incidence_large_survival_probas)
    return


if __name__ == "__main__":
    app.run()
