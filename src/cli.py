from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline.build_raw_from_preview import BuildConfig, build_from_previews
from data_pipeline.preprocess import preprocess
from ml.train import main as train_main
from utils import paths


def run_preprocess(args: argparse.Namespace) -> None:
    output = preprocess()
    print(f"Processed dataset written to {output}")


def run_build_raw(args: argparse.Namespace) -> None:
    config = BuildConfig(
        start_month=args.start_month,
        end_month=args.end_month,
        aggregate_mode=args.aggregate_mode,
    )
    waste_df, population_df = build_from_previews(
        waste_preview_path=Path(args.waste_preview) if args.waste_preview else None,
        population_preview_path=Path(args.population_preview)
        if args.population_preview
        else None,
        waste_output_path=Path(args.waste_output) if args.waste_output else None,
        population_output_path=Path(args.population_output)
        if args.population_output
        else None,
        config=config,
    )
    print(
        "Raw datasets built successfully:\n"
        f"  waste_records.csv rows: {len(waste_df)}\n"
        f"  population.csv rows: {len(population_df)}"
    )


def run_train(args: argparse.Namespace) -> None:
    dataset = args.dataset or paths.DATA_PROCESSED_DIR / "training_data.csv"
    metrics = train_main(dataset_path=Path(dataset))
    print("Training complete. Metrics:")
    for key, value in metrics.items():
        print(f"  {key.upper()}: {value:.3f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smart Waste Management Analytics CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser(
        "preprocess", help="Run the preprocessing pipeline"
    )
    preprocess_parser.set_defaults(func=run_preprocess)

    build_raw_parser = subparsers.add_parser(
        "build-raw",
        help="Generate raw dataset CSVs from preview files",
    )
    build_raw_parser.add_argument(
        "--waste-preview",
        type=str,
        help="Path to preview waste CSV (defaults to data/raw/waste_records_csv_preview.csv)",
    )
    build_raw_parser.add_argument(
        "--population-preview",
        type=str,
        help="Path to preview population CSV (defaults to data/raw/population_csv_preview.csv)",
    )
    build_raw_parser.add_argument(
        "--waste-output",
        type=str,
        help="Where to write the generated waste_records.csv (defaults to data/raw/waste_records.csv)",
    )
    build_raw_parser.add_argument(
        "--population-output",
        type=str,
        help="Where to write the generated population.csv (defaults to data/raw/population.csv)",
    )
    build_raw_parser.add_argument(
        "--start-month",
        type=str,
        default="2024-01",
        help="First month to generate (YYYY-MM, default: 2024-01)",
    )
    build_raw_parser.add_argument(
        "--end-month",
        type=str,
        default="2025-12",
        help="Last month to generate inclusive (YYYY-MM, default: 2025-12)",
    )
    build_raw_parser.add_argument(
        "--aggregate-mode",
        choices=["monthly_total", "daily_average"],
        default="monthly_total",
        help="How to interpret tonnage_tpd (default: monthly_total multiplies by days in month)",
    )
    build_raw_parser.set_defaults(func=run_build_raw)

    train_parser = subparsers.add_parser(
        "train", help="Train the waste forecasting model"
    )
    train_parser.add_argument(
        "--dataset",
        type=str,
        help="Path to processed dataset (defaults to data/processed/training_data.csv)",
    )
    train_parser.set_defaults(func=run_train)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

