from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from utils.logging import get_logger
from utils import paths


logger = get_logger(__name__)


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path, parse_dates=["date"])
    df = df.sort_values(["date", "zone_id"]).reset_index(drop=True)
    return df


def split_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    features = df.drop(columns=["waste_tons"])
    target = df["waste_tons"]
    return features, target


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    numeric_features = [
        "population_density",
        "avg_temp_c",
        "precipitation_mm",
        "waste_per_capita",
        "waste_tons_lag1",
        "waste_per_capita_lag1",
        "month",
    ]
    categorical_features = [
        "zone_id",
        "season",
        "collection_type",
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    logger.info("Training model on %s samples", len(X_train))
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    predictions = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }

    logger.info(
        "Evaluation metrics -> MAE: %.3f | RMSE: %.3f | R^2: %.3f",
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
    )
    return metrics


def save_artifacts(model: Pipeline, metrics: Dict[str, float]) -> None:
    paths.ensure_directories()
    model_path = paths.MODELS_DIR / "waste_forecast_model.pkl"
    metrics_path = paths.REPORTS_DIR / "training_metrics.json"

    logger.info("Persisting model to %s", model_path)
    joblib.dump(model, model_path)

    logger.info("Writing metrics to %s", metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))


def main(dataset_path: Path | None = None) -> Dict[str, float]:
    dataset_path = dataset_path or paths.DATA_PROCESSED_DIR / "training_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. "
            "Run the preprocessing step first."
        )

    logger.info("Loading dataset from %s", dataset_path)
    df = load_dataset(dataset_path)
    X, y = split_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    save_artifacts(model, metrics)

    return metrics


if __name__ == "__main__":
    main()

