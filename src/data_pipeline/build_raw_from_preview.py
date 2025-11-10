from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from utils.logging import get_logger
from utils import paths


logger = get_logger(__name__)


@dataclass(frozen=True)
class BuildConfig:
    start_month: str = "2024-01"
    end_month: str = "2025-12"
    aggregate_mode: str = "monthly_total"  # or "daily_average"


def _validate_aggregate_mode(mode: str) -> None:
    if mode not in {"monthly_total", "daily_average"}:
        raise ValueError(
            f"Unsupported aggregate_mode '{mode}'. "
            "Choose 'monthly_total' or 'daily_average'."
        )


def _period_range(start: str, end: str) -> Iterable[pd.Timestamp]:
    periods = pd.period_range(start=start, end=end, freq="M")
    return (period.to_timestamp() for period in periods)


def build_waste_records(
    waste_preview_path: Path,
    output_path: Path,
    config: BuildConfig,
) -> pd.DataFrame:
    """Convert preview waste data into pipeline-ready records."""
    _validate_aggregate_mode(config.aggregate_mode)

    logger.info("Loading waste preview from %s", waste_preview_path)
    waste_df = pd.read_csv(waste_preview_path)

    waste_df = waste_df.drop_duplicates(
        subset=["city", "zone_id", "collection_type"]
    ).reset_index(drop=True)

    required_cols = {"zone_id", "collection_type", "tonnage_tpd"}
    missing = required_cols.difference(waste_df.columns)
    if missing:
        raise ValueError(
            f"Waste preview is missing required columns: {', '.join(sorted(missing))}"
        )

    if waste_df["tonnage_tpd"].isna().any():
        raise ValueError("Waste preview contains NaN in 'tonnage_tpd'. Please fill first.")

    records = []
    for timestamp in _period_range(config.start_month, config.end_month):
        days_in_month = monthrange(timestamp.year, timestamp.month)[1]
        for row in waste_df.itertuples(index=False):
            if config.aggregate_mode == "monthly_total":
                waste_tons = float(row.tonnage_tpd) * days_in_month
            else:
                waste_tons = float(row.tonnage_tpd)

            records.append(
                {
                    "date": timestamp,
                    "zone_id": row.zone_id,
                    "collection_type": row.collection_type,
                    "waste_tons": waste_tons,
                }
            )

    output_df = pd.DataFrame.from_records(records)
    output_df = output_df.sort_values(["zone_id", "collection_type", "date"]).reset_index(
        drop=True
    )
    output_df = output_df.drop_duplicates(
        subset=["date", "zone_id", "collection_type"]
    ).reset_index(drop=True)

    logger.info("Writing expanded waste records to %s", output_path)
    output_df.to_csv(output_path, index=False)
    return output_df


def build_population(
    population_preview_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Convert population preview data into pipeline-ready records."""
    logger.info("Loading population preview from %s", population_preview_path)
    population_df = pd.read_csv(population_preview_path)

    required_cols = {"zone_id", "population_2025", "population_source_value", "land_area_km2"}
    missing = required_cols.difference(population_df.columns)
    if missing:
        raise ValueError(
            "Population preview missing columns: "
            f"{', '.join(sorted(missing))}"
        )

    population_df["population"] = population_df["population_2025"].fillna(
        population_df["population_source_value"]
    )

    if population_df["population"].isna().any():
        bad = population_df[population_df["population"].isna()]["zone_id"].tolist()
        raise ValueError(
            "Population preview has zone(s) without population values: "
            f"{', '.join(bad)}"
        )

    if population_df["land_area_km2"].isna().any():
        bad = population_df[population_df["land_area_km2"].isna()]["zone_id"].tolist()
        raise ValueError(
            "Population preview has zone(s) without land area (km²): "
            f"{', '.join(bad)}"
        )

    output_df = population_df.loc[:, ["zone_id", "population", "land_area_km2"]].rename(
        columns={"land_area_km2": "area_km2"}
    )
    output_df = output_df.sort_values("zone_id").reset_index(drop=True)

    logger.info("Writing population records to %s", output_path)
    output_df.to_csv(output_path, index=False)
    return output_df


def build_from_previews(
    waste_preview_path: Path | None = None,
    population_preview_path: Path | None = None,
    waste_output_path: Path | None = None,
    population_output_path: Path | None = None,
    config: BuildConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Materialise raw datasets from user-supplied preview CSVs."""
    paths.ensure_directories()
    config = config or BuildConfig()

    waste_preview_path = waste_preview_path or (
        paths.DATA_RAW_DIR / "waste_records_csv_preview.csv"
    )
    population_preview_path = population_preview_path or (
        paths.DATA_RAW_DIR / "population_csv_preview.csv"
    )
    waste_output_path = waste_output_path or (paths.DATA_RAW_DIR / "waste_records.csv")
    population_output_path = population_output_path or (
        paths.DATA_RAW_DIR / "population.csv"
    )

    logger.info(
        "Building raw datasets from previews | waste=%s | population=%s",
        waste_preview_path,
        population_preview_path,
    )

    waste_df = build_waste_records(
        waste_preview_path=waste_preview_path,
        output_path=waste_output_path,
        config=config,
    )
    population_df = build_population(
        population_preview_path=population_preview_path,
        output_path=population_output_path,
    )

    logger.info("Build complete: %d waste rows, %d population rows", len(waste_df), len(population_df))
    return waste_df, population_df


__all__ = ["build_from_previews", "BuildConfig"]


