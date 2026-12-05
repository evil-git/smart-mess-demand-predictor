"""Train, compare, validate, and persist the Smart Mess Demand prediction pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    COST_PER_PLATE_INR,
    DATA_PATH,
    KG_PER_PLATE,
    MEAL_TYPES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET_COL,
    TEST_PREDICTIONS_PATH,
)
from src.data_generator import generate_mess_dataset

MEAL_ORDER = {meal: idx for idx, meal in enumerate(MEAL_TYPES)}
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline fit strictly on training splits."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression error metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100.0)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically by unique date to prevent temporal leakage."""
    ordered = df.copy()
    ordered["_meal_ord"] = ordered["meal_type"].map(MEAL_ORDER)
    ordered = ordered.sort_values(["date", "hostel_name", "_meal_ord"]).drop(columns=["_meal_ord"])

    unique_dates = ordered["date"].drop_duplicates().tolist()
    n_dates = len(unique_dates)
    train_end = int(n_dates * train_frac)
    val_end = int(n_dates * (train_frac + val_frac))

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    train_df = ordered[ordered["date"].isin(train_dates)].reset_index(drop=True)
    val_df = ordered[ordered["date"].isin(val_dates)].reset_index(drop=True)
    test_df = ordered[ordered["date"].isin(test_dates)].reset_index(drop=True)
    return train_df, val_df, test_df


def compute_business_impact(
    df_slice: pd.DataFrame,
    ml_pred: np.ndarray,
    safety_buffer: float = 0.06,
) -> dict[str, float]:
    """Compare traditional static prep against ML-guided prep with safety buffer."""
    actual = df_slice[TARGET_COL].to_numpy()
    naive_prep = df_slice["naive_meals_prepared"].to_numpy()
    ml_prep = np.ceil(np.maximum(ml_pred, 0) * (1.0 + safety_buffer))

    naive_waste_plates = np.maximum(0, naive_prep - actual)
    ml_waste_plates = np.maximum(0, ml_prep - actual)

    naive_waste_kg = float(naive_waste_plates.sum() * KG_PER_PLATE)
    ml_waste_kg = float(ml_waste_plates.sum() * KG_PER_PLATE)
    waste_saved_kg = max(0.0, naive_waste_kg - ml_waste_kg)
    waste_reduction_pct = (
        (waste_saved_kg / naive_waste_kg * 100.0) if naive_waste_kg > 0 else 0.0
    )

    naive_stockout_pct = float(np.mean(naive_prep < actual) * 100.0)
    ml_stockout_pct = float(np.mean(ml_prep < actual) * 100.0)
    cost_saved_inr = float((naive_waste_plates.sum() - ml_waste_plates.sum()) * COST_PER_PLATE_INR)

    return {
        "naive_waste_kg": round(naive_waste_kg, 1),
        "ml_waste_kg": round(ml_waste_kg, 1),
        "waste_saved_kg": round(waste_saved_kg, 1),
        "waste_reduction_pct": round(waste_reduction_pct, 1),
        "naive_stockout_pct": round(naive_stockout_pct, 1),
        "ml_stockout_pct": round(ml_stockout_pct, 1),
        "estimated_cost_saved_inr": round(max(0.0, cost_saved_inr), 0),
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    test_preds_path: Path = TEST_PREDICTIONS_PATH,
    extra_rows: pd.DataFrame | None = None,
) -> dict:
    """Run full ML workflow: load/clean, chronological split, model comparison, save."""
    if not data_path.exists():
        generate_mess_dataset(output_path=data_path)

    df = pd.read_csv(data_path)
    if extra_rows is not None and len(extra_rows) > 0:
        df = pd.concat([df, extra_rows], ignore_index=True)

    # Validate rows: drop only rows missing target or invalid non-positive counts
    df = df.dropna(subset=[TARGET_COL]).copy()
    df = df[df[TARGET_COL] > 0].reset_index(drop=True)

    missing_summary = {
        col: int(df[col].isna().sum())
        for col in ALL_FEATURES
        if df[col].isna().sum() > 0
    }

    train_df, val_df, test_df = chronological_split(df)

    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET_COL].to_numpy()

    # 1. Naive baseline: mean demand per (hostel_name, meal_type) from training split
    meal_means = (
        train_df.groupby(["hostel_name", "meal_type"])[TARGET_COL].mean().to_dict()
    )
    global_mean = float(y_train.mean())
    val_naive = np.array(
        [
            meal_means.get((h, m), global_mean)
            for h, m in zip(val_df["hostel_name"], val_df["meal_type"])
        ]
    )
    train_naive = np.array(
        [
            meal_means.get((h, m), global_mean)
            for h, m in zip(train_df["hostel_name"], train_df["meal_type"])
        ]
    )

    model_candidates = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250, max_depth=6, learning_rate=0.06, min_samples_leaf=10, random_state=42
        ),
    }

    comparison: list[dict] = [
        {
            "model": "Naive Meal-Mean Baseline",
            "train_mae": regression_metrics(y_train, train_naive)["mae"],
            **{f"val_{k}": v for k, v in regression_metrics(y_val, val_naive).items()},
        }
    ]

    trained_pipelines: dict[str, Pipeline] = {}
    for name, estimator in model_candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)

        comparison.append(
            {
                "model": name,
                "train_mae": regression_metrics(y_train, train_pred)["mae"],
                **{f"val_{k}": v for k, v in regression_metrics(y_val, val_pred).items()},
            }
        )
        trained_pipelines[name] = pipe

    # Select best ML candidate by lowest validation MAE
    ml_rows = [row for row in comparison if row["model"] != "Naive Meal-Mean Baseline"]
    best_row = min(ml_rows, key=lambda r: r["val_mae"])
    best_model_name = best_row["model"]

    # Refit selected model architecture on Train + Validation before final Test evaluation
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    X_train_val = train_val_df[ALL_FEATURES]
    y_train_val = train_val_df[TARGET_COL].to_numpy()

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", model_candidates[best_model_name]),
        ]
    )
    final_pipeline.fit(X_train_val, y_train_val)

    # Train quantile interval models (P10 lower & P90 upper bounds) for uncertainty-aware prep
    q10_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.10,
                    max_iter=200,
                    max_depth=6,
                    learning_rate=0.06,
                    min_samples_leaf=10,
                    random_state=42,
                ),
            ),
        ]
    )
    q90_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.90,
                    max_iter=200,
                    max_depth=6,
                    learning_rate=0.06,
                    min_samples_leaf=10,
                    random_state=42,
                ),
            ),
        ]
    )
    q10_pipeline.fit(X_train_val, y_train_val)
    q90_pipeline.fit(X_train_val, y_train_val)

    test_pred = np.clip(final_pipeline.predict(X_test), 0, None)
    test_q10 = np.clip(q10_pipeline.predict(X_test), 0, None)
    test_q90 = np.clip(q90_pipeline.predict(X_test), 0, None)
    interval_coverage = float(
        np.mean((y_test >= np.minimum(test_q10, test_q90)) & (y_test <= np.maximum(test_q10, test_q90))) * 100.0
    )
    test_metrics = regression_metrics(y_test, test_pred)

    # Naive baseline evaluated on test set for fair comparison
    tv_meal_means = (
        train_val_df.groupby(["hostel_name", "meal_type"])[TARGET_COL].mean().to_dict()
    )
    tv_global = float(y_train_val.mean())
    test_naive_pred = np.array(
        [
            tv_meal_means.get((h, m), tv_global)
            for h, m in zip(test_df["hostel_name"], test_df["meal_type"])
        ]
    )
    test_naive_metrics = regression_metrics(y_test, test_naive_pred)

    # Slice-based error analysis on test set
    eval_df = test_df.copy()
    eval_df["predicted_meals"] = np.round(test_pred).astype(int)
    eval_df["abs_error"] = np.abs(eval_df[TARGET_COL] - eval_df["predicted_meals"])

    slice_by_hostel = (
        eval_df.groupby("hostel_name")["abs_error"].mean().round(2).to_dict()
    )
    slice_by_meal = (
        eval_df.groupby("meal_type")["abs_error"].mean().round(2).to_dict()
    )
    slice_by_phase = (
        eval_df.groupby("semester_phase")["abs_error"].mean().round(2).to_dict()
    )

    # Permutation importance on raw input features (interpretable for students)
    perm = permutation_importance(
        final_pipeline, X_test, y_test, n_repeats=10, random_state=42, scoring="neg_mean_absolute_error"
    )
    feature_importance = sorted(
        [
            {"feature": feat, "importance_mae": round(float(imp), 2)}
            for feat, imp in zip(ALL_FEATURES, perm.importances_mean)
        ],
        key=lambda x: x["importance_mae"],
        reverse=True,
    )

    business_impact = compute_business_impact(test_df, test_pred, safety_buffer=0.06)

    # Persist model artifact, test predictions, and metrics summary
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "q10_pipeline": q10_pipeline,
            "q90_pipeline": q90_pipeline,
            "model_name": best_model_name,
            "features": ALL_FEATURES,
            "meal_means": tv_meal_means,
        },
        model_path,
    )

    eval_df.to_csv(test_preds_path, index=False)

    summary = {
        "dataset_rows": int(len(df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "missing_values_handled": missing_summary,
        "selected_model": best_model_name,
        "validation_comparison": comparison,
        "test_metrics": test_metrics,
        "interval_coverage_pct": round(interval_coverage, 1),
        "test_naive_metrics": test_naive_metrics,
        "slice_mae_by_hostel": slice_by_hostel,
        "slice_mae_by_meal": slice_by_meal,
        "slice_mae_by_phase": slice_by_phase,
        "feature_importance": feature_importance,
        "business_impact_test_period": business_impact,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Best Model: {results['selected_model']}")
    print(f"Test Metrics: {results['test_metrics']}")
    print(f"Business Impact (Test ~55 days): {results['business_impact_test_period']}")
