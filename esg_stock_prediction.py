from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - optional dependency
    XGBRegressor = None

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


TARGET = "Future_6M_Excess_Return"
RANDOM_SEED = 42

ESG_FEATURES = [
    "Total_ESG_Risk",
    "Environmental_Risk",
    "Social_Risk",
    "Governance_Risk",
    "Controversy_Score",
    "ESG_Risk_Percentile_Num",
]

TRADITIONAL_NUMERIC_FEATURES = [
    "Past_12M_Return",
    "Past_6M_Return",
    "Volatility_2023",
]

TRADITIONAL_CATEGORICAL_FEATURES = ["Sector"]


def pearson_corr(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def spearman_corr(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    x_rank = pd.Series(x).rank(method="average")
    y_rank = pd.Series(y).rank(method="average")
    return pearson_corr(x_rank, y_rank)


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def out_of_sample_r2(y_true: pd.Series, y_pred: np.ndarray, train_mean: float) -> float:
    numerator = np.sum((y_true.to_numpy() - y_pred) ** 2)
    denominator = np.sum((y_true.to_numpy() - train_mean) ** 2)
    if denominator == 0:
        return np.nan
    return float(1 - numerator / denominator)


def clean_feature_name(name: str) -> str:
    return (
        name.replace("num__", "")
        .replace("cat__", "")
        .replace("Sector_", "Sector_")
        .strip()
    )


def safe_column_name(*parts: str) -> str:
    value = "_".join(parts)
    for char in [" ", "-", "/", "|"]:
        value = value.replace(char, "_")
    while "__" in value:
        value = value.replace("__", "_")
    return value.strip("_")


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - for older scikit-learn versions
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("cat", make_one_hot_encoder(), categorical_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_models(seed: int) -> dict[str, object]:
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Ridge": RidgeCV(alphas=np.logspace(-4, 4, 40)),
        "LASSO": LassoCV(alphas=np.logspace(-4, 1, 80), cv=5, random_state=seed, max_iter=100_000),
        "Random Forest": RandomForestRegressor(
            n_estimators=500,
            max_depth=4,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=350,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=5.0,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=-1,
        )
    return models


def top_bottom_spread(
    df: pd.DataFrame,
    prediction_col: str,
    target_col: str = TARGET,
    fraction: float = 0.20,
) -> dict[str, float]:
    d = df[[prediction_col, target_col]].dropna().sort_values(prediction_col, ascending=False)
    group_size = max(1, int(math.floor(fraction * len(d))))
    top = d.head(group_size)
    bottom = d.tail(group_size)
    return {
        "N": float(len(d)),
        "Group size": float(group_size),
        "Top average return": float(top[target_col].mean()),
        "Bottom average return": float(bottom[target_col].mean()),
        "Top minus bottom spread": float(top[target_col].mean() - bottom[target_col].mean()),
    }


def bootstrap_spread(
    df: pd.DataFrame,
    prediction_col: str,
    rng: np.random.Generator,
    n_bootstrap: int,
    target_col: str = TARGET,
) -> dict[str, float]:
    values = []
    n = len(df)
    for _ in range(n_bootstrap):
        sample = df.iloc[rng.integers(0, n, n)]
        values.append(top_bottom_spread(sample, prediction_col, target_col)["Top minus bottom spread"])
    values = np.asarray(values)
    actual = top_bottom_spread(df, prediction_col, target_col)
    return {
        "Actual spread": actual["Top minus bottom spread"],
        "Bootstrap mean spread": float(values.mean()),
        "95% CI lower": float(np.quantile(values, 0.025)),
        "95% CI upper": float(np.quantile(values, 0.975)),
        "Share positive": float((values > 0).mean()),
    }


def permutation_ic(
    df: pd.DataFrame,
    prediction_col: str,
    rng: np.random.Generator,
    n_permutations: int,
    target_col: str = TARGET,
) -> dict[str, float]:
    d = df[[prediction_col, target_col]].dropna()
    x = d[prediction_col].to_numpy()
    y = d[target_col].to_numpy()
    actual_pearson = pearson_corr(x, y)
    actual_rank = spearman_corr(x, y)
    null_pearson = np.empty(n_permutations)
    null_rank = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(y)
        null_pearson[i] = pearson_corr(x, shuffled)
        null_rank[i] = spearman_corr(x, shuffled)
    return {
        "Pearson IC": actual_pearson,
        "Pearson p-value": float((np.abs(null_pearson) >= abs(actual_pearson)).mean()),
        "Rank IC": actual_rank,
        "Rank IC p-value": float((np.abs(null_rank) >= abs(actual_rank)).mean()),
        "Null rank IC SD": float(np.nanstd(null_rank)),
    }


def sector_neutral_esg_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = ["Sector", "Total_ESG_Risk", TARGET]
    d = df.dropna(subset=required).copy()
    d["ESG within-sector percentile"] = d.groupby("Sector")["Total_ESG_Risk"].rank(pct=True)
    d["Sector-adjusted return"] = d[TARGET] - d.groupby("Sector")[TARGET].transform("mean")

    by_sector_rows = []
    low_groups = []
    high_groups = []
    for sector, group in d.groupby("Sector"):
        if len(group) < 8:
            continue
        k = max(1, int(math.floor(0.25 * len(group))))
        low = group.nsmallest(k, "Total_ESG_Risk")
        high = group.nlargest(k, "Total_ESG_Risk")
        low_groups.append(low)
        high_groups.append(high)
        by_sector_rows.append(
            {
                "Sector": sector,
                "N": len(group),
                "Tail size": k,
                "Low ESG-risk avg excess return": low[TARGET].mean(),
                "High ESG-risk avg excess return": high[TARGET].mean(),
                "Low minus high spread": low[TARGET].mean() - high[TARGET].mean(),
            }
        )

    low_all = pd.concat(low_groups, ignore_index=True)
    high_all = pd.concat(high_groups, ignore_index=True)
    summary = pd.DataFrame(
        [
            {
                "Metric": "Sector-neutral low ESG-risk group",
                "Value": low_all[TARGET].mean(),
                "N": len(low_all),
            },
            {
                "Metric": "Sector-neutral high ESG-risk group",
                "Value": high_all[TARGET].mean(),
                "N": len(high_all),
            },
            {
                "Metric": "Low minus high sector-neutral spread",
                "Value": low_all[TARGET].mean() - high_all[TARGET].mean(),
                "N": len(low_all) + len(high_all),
            },
            {
                "Metric": "Spearman corr: within-sector ESG percentile vs excess return",
                "Value": spearman_corr(d["ESG within-sector percentile"], d[TARGET]),
                "N": len(d),
            },
            {
                "Metric": "Spearman corr: ESG risk vs sector-adjusted return",
                "Value": spearman_corr(d["Total_ESG_Risk"], d["Sector-adjusted return"]),
                "N": len(d),
            },
        ]
    )
    by_sector = pd.DataFrame(by_sector_rows).sort_values("Sector")
    return summary, by_sector


def sector_adjusted_correlations(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["Sector", TARGET]).copy()
    d["Sector-adjusted return"] = d[TARGET] - d.groupby("Sector")[TARGET].transform("mean")
    predictors = ESG_FEATURES + TRADITIONAL_NUMERIC_FEATURES
    rows = []
    for col in predictors:
        rows.append(
            {
                "Predictor": col,
                "Correlation with sector-adjusted return": pearson_corr(d[col], d["Sector-adjusted return"]),
                "Rank correlation with sector-adjusted return": spearman_corr(d[col], d["Sector-adjusted return"]),
            }
        )
    return pd.DataFrame(rows)


def sector_adjusted_portfolio_results(
    test_predictions: pd.DataFrame,
    full_data: pd.DataFrame,
    model_columns: dict[str, str],
) -> pd.DataFrame:
    sector_means = full_data.groupby("Sector")[TARGET].mean()
    d = test_predictions.copy()
    d["Sector-adjusted return"] = d[TARGET] - d["Sector"].map(sector_means)
    rows = []
    for label, col in model_columns.items():
        spread = top_bottom_spread(d, col, "Sector-adjusted return")
        rows.append(
            {
                "Prediction model": label,
                "Group size": spread["Group size"],
                "Top avg sector-adjusted return": spread["Top average return"],
                "Bottom avg sector-adjusted return": spread["Bottom average return"],
                "Spread": spread["Top minus bottom spread"],
                "Rank IC": spearman_corr(d[col], d["Sector-adjusted return"]),
            }
        )
    return pd.DataFrame(rows).sort_values("Spread", ascending=False)


def outlier_influence(test_predictions: pd.DataFrame, prediction_col: str) -> pd.DataFrame:
    rows = []
    for k_remove in [0, 1, 2, 3, 5]:
        d = test_predictions.copy()
        if k_remove:
            remove_index = d[TARGET].abs().nlargest(k_remove).index
            d = d.drop(index=remove_index)
        spread = top_bottom_spread(d, prediction_col)
        rows.append(
            {
                "Extreme firms removed": k_remove,
                "Remaining firms": spread["N"],
                "Group size": spread["Group size"],
                "Top minus bottom spread": spread["Top minus bottom spread"],
                "Rank IC": spearman_corr(d[prediction_col], d[TARGET]),
            }
        )
    return pd.DataFrame(rows)


def extract_model_diagnostics(
    fitted_pipeline: Pipeline,
    model_name: str,
    feature_set_name: str,
    output_dir: Path,
) -> None:
    model = fitted_pipeline.named_steps["model"]
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    feature_names = [clean_feature_name(name) for name in preprocessor.get_feature_names_out()]

    if model_name == "LASSO" and hasattr(model, "coef_"):
        coef = pd.DataFrame(
            {
                "Feature": feature_names,
                "Coefficient": model.coef_,
                "Abs coefficient": np.abs(model.coef_),
            }
        ).sort_values("Abs coefficient", ascending=False)
        coef["Feature group"] = np.where(
            coef["Feature"].str.contains("ESG|Environmental|Social|Governance|Controversy"),
            "ESG",
            "Traditional",
        )
        coef.to_csv(output_dir / f"lasso_coefficients_{safe_column_name(feature_set_name).lower()}.csv", index=False)

    if model_name in {"Random Forest", "XGBoost"} and hasattr(model, "feature_importances_"):
        importance = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        file_name = f"{safe_column_name(model_name).lower()}_importance_{safe_column_name(feature_set_name).lower()}.csv"
        importance.to_csv(output_dir / file_name, index=False)


def train_and_evaluate(
    data: pd.DataFrame,
    output_tables: Path,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    feature_sets = {
        "ESG only": {
            "numeric": ESG_FEATURES,
            "categorical": [],
        },
        "Traditional only": {
            "numeric": TRADITIONAL_NUMERIC_FEATURES,
            "categorical": TRADITIONAL_CATEGORICAL_FEATURES,
        },
        "Full": {
            "numeric": TRADITIONAL_NUMERIC_FEATURES + ESG_FEATURES,
            "categorical": TRADITIONAL_CATEGORICAL_FEATURES,
        },
    }

    required_cols = sorted({TARGET, *ESG_FEATURES, *TRADITIONAL_NUMERIC_FEATURES, *TRADITIONAL_CATEGORICAL_FEATURES})
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = data.dropna(subset=required_cols).copy()
    train, test = train_test_split(df, test_size=0.20, random_state=seed, shuffle=True)
    y_train = train[TARGET]
    y_test = test[TARGET]
    train_mean = float(y_train.mean())

    result_rows = []
    prediction_cols = test[["Ticker", "Company", "Sector", "Future_6M_Return", TARGET]].copy()
    selected_model_columns: dict[str, str] = {}

    for feature_set_name, feature_set in feature_sets.items():
        numeric = feature_set["numeric"]
        categorical = feature_set["categorical"]
        preprocessor = build_preprocessor(numeric, categorical)
        X_train = train[numeric + categorical]
        X_test = test[numeric + categorical]

        for model_name, estimator in build_models(seed).items():
            pipeline = Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            col_name = "Pred_" + safe_column_name(model_name, feature_set_name)
            prediction_cols[col_name] = predictions

            label = f"{model_name} | {feature_set_name}"
            result_rows.append(
                {
                    "Model": model_name,
                    "Feature set": feature_set_name,
                    "RMSE": rmse(y_test, predictions),
                    "MAE": mae(y_test, predictions),
                    "Out-of-sample R2": out_of_sample_r2(y_test, predictions, train_mean),
                    "Pearson IC": pearson_corr(predictions, y_test),
                    "Rank IC": spearman_corr(predictions, y_test),
                    "Top-bottom spread": top_bottom_spread(
                        pd.DataFrame({col_name: predictions, TARGET: y_test.to_numpy()}),
                        col_name,
                    )["Top minus bottom spread"],
                }
            )

            if model_name in {"LASSO", "XGBoost"} and feature_set_name in {"Traditional only", "Full", "ESG only"}:
                selected_model_columns[label] = col_name

            extract_model_diagnostics(pipeline, model_name, feature_set_name, output_tables)

    results = pd.DataFrame(result_rows).sort_values("RMSE")
    prediction_cols.to_csv(output_tables / "test_predictions.csv", index=False)
    results.to_csv(output_tables / "model_results.csv", index=False)
    return results, prediction_cols, selected_model_columns


def run_robustness_checks(
    data: pd.DataFrame,
    test_predictions: pd.DataFrame,
    model_columns: dict[str, str],
    output_tables: Path,
    seed: int,
    n_bootstrap: int,
    n_permutations: int,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    sector_summary, sector_by_sector = sector_neutral_esg_tests(data)
    sector_corr = sector_adjusted_correlations(data)
    sector_portfolios = sector_adjusted_portfolio_results(test_predictions, data, model_columns)

    boot_rows = []
    perm_rows = []
    for label, col in model_columns.items():
        boot = bootstrap_spread(test_predictions, col, rng, n_bootstrap)
        boot["Prediction model"] = label
        boot_rows.append(boot)
        perm = permutation_ic(test_predictions, col, rng, n_permutations)
        perm["Prediction model"] = label
        perm_rows.append(perm)

    bootstrap = pd.DataFrame(boot_rows)[
        ["Prediction model", "Actual spread", "Bootstrap mean spread", "95% CI lower", "95% CI upper", "Share positive"]
    ]
    permutation = pd.DataFrame(perm_rows)[
        ["Prediction model", "Pearson IC", "Pearson p-value", "Rank IC", "Rank IC p-value", "Null rank IC SD"]
    ]

    outlier_col = model_columns.get("LASSO | Traditional only")
    outliers = pd.DataFrame()
    if outlier_col is not None:
        outliers = outlier_influence(test_predictions, outlier_col)

    outputs = {
        "sector_neutral_esg_summary": sector_summary,
        "sector_neutral_esg_by_sector": sector_by_sector,
        "sector_adjusted_return_correlations": sector_corr,
        "sector_adjusted_portfolio_results": sector_portfolios,
        "portfolio_bootstrap_inference": bootstrap,
        "rank_ic_permutation_tests": permutation,
        "outlier_influence_lasso_traditional": outliers,
    }
    for name, table in outputs.items():
        table.to_csv(output_tables / f"{name}.csv", index=False)
    return outputs


def make_figures(results: pd.DataFrame, robustness_outputs: dict[str, pd.DataFrame], figures_dir: Path) -> None:
    if plt is None:
        print("matplotlib is not installed; skipping figure generation.")
        return

    figures_dir.mkdir(parents=True, exist_ok=True)

    top_results = results.sort_values("RMSE").head(10).copy()
    top_results["Label"] = top_results["Model"] + " | " + top_results["Feature set"]
    plt.figure(figsize=(10, 5))
    plt.barh(top_results["Label"], top_results["RMSE"])
    plt.gca().invert_yaxis()
    plt.xlabel("RMSE")
    plt.title("Model performance on 6-month excess returns")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_rmse_comparison.png", dpi=180)
    plt.close()

    sector_corr = robustness_outputs["sector_adjusted_return_correlations"].copy()
    plt.figure(figsize=(10, 5))
    plt.barh(sector_corr["Predictor"], sector_corr["Rank correlation with sector-adjusted return"])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Rank correlation")
    plt.title("Predictors vs sector-adjusted future returns")
    plt.tight_layout()
    plt.savefig(figures_dir / "sector_adjusted_rank_correlations.png", dpi=180)
    plt.close()

    permutation = robustness_outputs["rank_ic_permutation_tests"].copy()
    plt.figure(figsize=(10, 5))
    plt.barh(permutation["Prediction model"], permutation["Rank IC"])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Rank IC")
    plt.title("Out-of-sample rank information coefficient")
    plt.tight_layout()
    plt.savefig(figures_dir / "rank_ic_by_model.png", dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ESG stock-return prediction project.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data_processed/final_esg_stock_dataset.csv"),
        help="Path to the processed modelling dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("github_outputs"),
        help="Directory where tables and figures will be saved.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--n-permutations", type=int, default=5000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_tables = args.output_dir / "tables"
    output_figures = args.output_dir / "figures"
    output_tables.mkdir(parents=True, exist_ok=True)
    output_figures.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    results, test_predictions, model_columns = train_and_evaluate(data, output_tables, args.seed)
    robustness_outputs = run_robustness_checks(
        data=data,
        test_predictions=test_predictions,
        model_columns=model_columns,
        output_tables=output_tables,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        n_permutations=args.n_permutations,
    )
    make_figures(results, robustness_outputs, output_figures)

    print("\nESG stock prediction analysis complete.")
    print(f"Tables saved to: {output_tables}")
    print(f"Figures saved to: {output_figures}")
    print("\nTop 5 models by RMSE:")
    print(results.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
