"""Explore economic, social and healthcare indicators associated with U.S. life expectancy.

Source: World Bank Indicators API, 2000–2024.
Author: Nicolas Meythaler.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import linregress
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "visualizations" / "generated"
RESULTS = ROOT / "results" / "generated"
API = "https://api.worldbank.org/v2"
TARGET = "Life Expectancy"
INDICATORS = {
    "GDP per Capita": "NY.GDP.PCAP.PP.KD",
    "Unemployment": "SL.UEM.TOTL.ZS",
    "Inflation": "FP.CPI.TOTL.ZG",
    TARGET: "SP.DYN.LE00.IN",
    "Infant Mortality": "SP.DYN.IMRT.IN",
    "Internet Access": "IT.NET.USER.ZS",
    "Electricity Access": "EG.ELC.ACCS.ZS",
    "Population": "SP.POP.TOTL",
    "Health Expenditure": "SH.XPD.CHEX.GD.ZS",
    "Suicide Rate": "SH.STA.SUIC.P5",
    "Drinking Water Access": "SH.H2O.BASW.ZS",
}
PREDICTORS = [name for name in INDICATORS if name != TARGET]
# Exclude electricity access from correlation and regression: no variance in original data.
MODEL_PREDICTORS = [name for name in PREDICTORS if name != "Electricity Access"]
QUANTITATIVE = [TARGET, *MODEL_PREDICTORS]


def fetch_indicators():
    """Retrieve and reshape annual World Bank data; retain missing values."""
    codes = ";".join(INDICATORS.values())
    response = requests.get(
        f"{API}/country/USA/indicator/{codes}",
        params={"format": "json", "date": "2000:2024", "per_page": 20000, "source": 2},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        raise ValueError("World Bank API did not return indicator observations.")
    if int(payload[0].get("pages", 1)) > 1:
        raise ValueError("Unexpected pagination: adjust per_page before continuing.")
    records = pd.json_normalize(payload[1])
    df = records.pivot(
        index=["countryiso3code", "country.value", "date"],
        columns="indicator.id",
        values="value",
    ).reset_index()
    df = df.rename(columns={
        "countryiso3code": "Country ID",
        "country.value": "Country",
        "date": "Year",
        **{code: name for name, code in INDICATORS.items()},
    })
    df = df.reindex(columns=["Country ID", "Country", "Year", *INDICATORS])
    df["Country ID"] = df["Country ID"].astype("category")
    df["Country"] = df["Country"].astype("category")
    df["Year"] = df["Year"].astype("int64")
    for indicator in INDICATORS:
        df[indicator] = pd.to_numeric(df[indicator], errors="raise")
    df["Population"] = df["Population"].astype("Int64")
    df = df.sort_values("Year").reset_index(drop=True)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / "indicators.csv", index=False, na_rep="NA")
    return df


def describe_data(df):
    """Inspect distributions, types, missingness and descriptive statistics."""
    print("DESCRIPTIVE STATISTICS")
    print(df.describe(include="all").to_string())
    print("\nDATA TYPES\n", df.dtypes.to_string())
    print("\nMISSING VALUES\n", df.isna().sum().to_string())
    print("\nSKEWNESS\n", df[QUANTITATIVE].skew().to_string())
    return df.describe()


def save_figure(fig, filename, show=False):
    """Save before displaying or closing to avoid blank exported plots."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def visualize_data(df, show=False):
    """Produce univariate distributions and bivariate relationship plots."""
    sns.set_theme(style="whitegrid")
    # Quantitative distributions; original project omitted constant electricity access.
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for name, ax in zip(QUANTITATIVE, axes.flat):
        sns.histplot(data=df, x=name, kde=True, ax=ax)
        ax.set_title(name)
    save_figure(fig, "quantitative_distributions.png", show)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for name, ax in zip(["Country ID", "Country"], axes.flat):
        sns.countplot(data=df, x=name, ax=ax)
        ax.set_title(name)
    save_figure(fig, "qualitative_distributions.png", show)

    fig, ax = plt.subplots(figsize=(5, 5))
    sns.boxplot(data=df, y=TARGET, ax=ax)
    ax.set_title("Distribution of Life Expectancy")
    save_figure(fig, "life_expectancy_boxplot.png", show)

    # Pearson correlations use the available pairs of observations.
    correlation = df[QUANTITATIVE].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, ax=ax)
    ax.set_title("Pearson Correlation Between Quantitative Variables")
    save_figure(fig, "correlation_heatmap.png", show)

    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    for name, ax in zip(PREDICTORS, axes.flat):
        sns.scatterplot(data=df, x=name, y=TARGET, ax=ax)
        ax.set_title(name)
    save_figure(fig, "predictor_relationships.png", show)
    return correlation


def simple_regressions(df):
    """Fit one predictor at a time, reporting sample sizes explicitly."""
    rows = []
    for name in MODEL_PREDICTORS:
        pairs = df[[name, TARGET]].dropna().astype(float)
        if len(pairs) < 3 or pairs[name].nunique() < 2:
            raise ValueError(f"Insufficient variation or observations for {name}.")
        fit = linregress(pairs[name], pairs[TARGET])
        rows.append({"Predictor": name, "n": len(pairs),
                     "R-squared": fit.rvalue ** 2, "p-value": fit.pvalue})
    return pd.DataFrame(rows).set_index("Predictor")


def plot_simple_regressions(df, show=False):
    """Visualize the three predictors selected in the original project."""
    selected = ["Infant Mortality", "Inflation", "GDP per Capita"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for name, ax in zip(selected, axes.flat):
        sns.regplot(data=df, x=name, y=TARGET, ax=ax)
        ax.set_title(name)
    save_figure(fig, "simple_regressions.png", show)


def multiple_regression(df, show=False):
    """Fit the original nine-predictor model using complete cases and standardized X."""
    clean = df.dropna(subset=[*MODEL_PREDICTORS, TARGET])
    X = clean[MODEL_PREDICTORS].astype(float)
    y = clean[TARGET].astype(float)
    if len(clean) <= len(MODEL_PREDICTORS) + 1:
        raise ValueError("Too few complete observations for regression inference.")
    if (X.nunique() < 2).any():
        raise ValueError("A predictor has no variation in the complete-case sample.")
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X),
                            columns=MODEL_PREDICTORS, index=X.index)
    model = LinearRegression().fit(X_scaled, y)
    predicted = model.predict(X_scaled)
    # OLS supplies overall and individual significance tests.
    ols = sm.OLS(y, sm.add_constant(X_scaled)).fit()
    coefficients = pd.DataFrame({
        "Coefficient (per predictor SD)": ols.params[MODEL_PREDICTORS],
        "p-value": ols.pvalues[MODEL_PREDICTORS],
    })
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=y, y=predicted, ax=ax)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], color="red", linestyle="--")
    ax.set(xlabel="Actual life expectancy (years)", ylabel="Fitted life expectancy (years)",
           title="Multiple Linear Regression (In-Sample)")
    save_figure(fig, "multiple_regression.png", show)
    return clean, ols, coefficients


def write_results(df, correlation, available, comparable, ols, coefficients):
    """Export computed statistics rather than hard-coding historical findings."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    available.to_csv(RESULTS / "simple_regression_available_pairs.csv")
    comparable.to_csv(RESULTS / "simple_regression_complete_cases.csv")
    coefficients.to_csv(RESULTS / "multiple_regression_coefficients.csv")
    correlation.to_csv(RESULTS / "correlations.csv")
    report = (
        "U.S. LIFE EXPECTANCY ANALYSIS (2000–2024)\n"
        "Results from the current World Bank download.\n\n"
        f"Observations: {len(df)}\n"
        f"Descriptive statistics:\n{df.describe().to_string()}\n\n"
        f"Missing values:\n{df.isna().sum().to_string()}\n\n"
        f"Simple regressions (available pairs):\n{available.to_string()}\n\n"
        f"Simple regressions (same complete cases as multiple regression):\n{comparable.to_string()}\n\n"
        f"Multiple regression: n={int(ols.nobs)}, R-squared={ols.rsquared:.6f}, "
        f"adjusted R-squared={ols.rsquared_adj:.6f}, overall p-value={ols.f_pvalue:.6g}\n\n"
        f"Coefficients (X standardized, y in years):\n{coefficients.to_string()}\n\n"
        "Exploratory, in-sample analysis; associations are not causal. "
        "Multicollinearity, time trends, missing observations and a small sample limit inference.\n"
    )
    (RESULTS / "statistical_results.txt").write_text(report, encoding="utf-8")
    print(report)


def main():
    df = fetch_indicators()
    describe_data(df)
    correlation = visualize_data(df)
    available = simple_regressions(df)
    plot_simple_regressions(df)
    clean, ols, coefficients = multiple_regression(df)
    comparable = simple_regressions(clean)
    write_results(df, correlation, available, comparable, ols, coefficients)


if __name__ == "__main__":
    main()

# AI usage disclosure (original project):
# ChatGPT assisted with World Bank API requests and JSON extraction, data
# visualization, understanding and implementing scipy.stats.linregress,
# statsmodels.api.OLS, LinearRegression and StandardScaler, and calculating
# and interpreting R-squared, p-values, coefficients and significance.
# ChatGPT also assisted with repository refactoring and documentation.
