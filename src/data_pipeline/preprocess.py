from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from utils.logging import get_logger
from utils import paths


logger = get_logger(__name__)


def load_sources(
    waste_path: Path, population_path: Path, weather_path: Path
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw source dataframes."""
    waste = pd.read_csv(waste_path, parse_dates=["date"])
    population = pd.read_csv(population_path)
    weather = pd.read_csv(weather_path, parse_dates=["date"])
    return waste, population, weather


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features used for modeling."""
    df = df.sort_values(["zone_id", "collection_type", "date"]).copy()

    df["population_density"] = df["population"] / df["area_km2"]
    df["waste_per_capita"] = (df["waste_tons"] * 1_000) / df["population"]

    df["month"] = df["date"].dt.month
    df["season"] = df["month"].apply(month_to_season)
    df["year"] = df["date"].dt.year

    df["waste_tons_lag1"] = df.groupby(["zone_id", "collection_type"])["waste_tons"].shift(1)
    df["waste_per_capita_lag1"] = df.groupby(["zone_id", "collection_type"])["waste_per_capita"].shift(1)

    lag_cols = ["waste_tons_lag1", "waste_per_capita_lag1"]
    df[lag_cols] = (
        df.groupby(["zone_id", "collection_type"])[lag_cols].ffill()
    )
    df = df.dropna(subset=lag_cols)
    return df


def month_to_season(month: int) -> str:
    """Map month integer to meteorological season."""
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def preprocess(
    waste_path: Path | None = None,
    population_path: Path | None = None,
    weather_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Run preprocessing pipeline and output tidy dataset."""
    paths.ensure_directories()

    waste_path = waste_path or paths.DATA_RAW_DIR / "waste_records.csv"
    population_path = population_path or paths.DATA_RAW_DIR / "population.csv"
    weather_path = weather_path or paths.DATA_RAW_DIR / "weather.csv"
    output_path = output_path or paths.DATA_PROCESSED_DIR / "training_data.csv"

    logger.info("Loading raw datasets")
    waste_df, population_df, weather_df = load_sources(
        waste_path, population_path, weather_path
    )

    logger.info("Merging datasets")
    combined = (
        waste_df.merge(population_df, on="zone_id", how="left")
        .merge(weather_df, on=["zone_id", "date"], how="left")
    )
    combined = combined.drop_duplicates(subset=["date", "zone_id", "collection_type"]).reset_index(drop=True)

    logger.info("Engineering features")
    featured = engineer_features(combined)

    logger.info("Saving processed dataset to %s", output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":
    preprocess()

