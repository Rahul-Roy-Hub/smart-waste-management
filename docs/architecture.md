## System Architecture Overview

This document elaborates on the Smart Waste Management Analytics platform, covering the system design, data pipeline, machine learning workflow, and presentation layer. It reflects the current codebase (CLI-driven pipeline, consolidated XGBoost model, Streamlit dashboard).

### 1. High-Level Architecture

```
Raw Data Sources ─────────┐
                          ▼
                 Ingestion Scripts
                          ▼
             Data Lake / Raw Storage (CSV/Parquet)
                          ▼
            Cleaning & Transformation Pipeline
                          ▼
                Feature Engineering Module
                          ▼
           Training & Evaluation (ML Pipelines)
                          ▼
        Model Registry & Prediction Orchestrator
                          ▼
 Analytics Warehouse (SQLite/Postgres) ──► Dashboards & Reports
                          ▲                         ▲
                          └───────── Batch Imports ─┘
```

Each block can be implemented as an independent module, enabling modular experimentation and iterative improvements.

### 2. Data Sources

- **Waste previews**: Zone-level tonnage-per-day templates (monthly expansion handled in `build_raw_from_preview.py`).
- **Population previews**: Resident counts and land area per zone (used to compute density).
- **Weather data**: Daily temperature and precipitation aggregated to monthly averages/totals.
- **Optional extensions** (not yet implemented): API-driven feeds, holiday/event calendars, recycling programme metadata.

### 3. Data Pipeline

| Stage                     | Description                                                                    | Code / Tooling                    |
|---------------------------|--------------------------------------------------------------------------------|----------------------------------|
| Preview ingestion         | Read template CSVs for waste & population                                     | `build_raw_from_preview.py`      |
| Monthly expansion         | Generate per-month waste tonnage, deduplicate outputs                          | `build_waste_records()`          |
| Weather aggregation       | Collapse daily weather to monthly averages / totals (zone-aligned)             | `data/raw/weather.csv` pre-step  |
| Integration               | Merge waste, population, weather on (`zone_id`, `date`); enforce dedupe        | `preprocess.py::load_sources`    |
| Feature engineering       | Density, per-capita waste, meteorological season, lagged features (ffill)      | `preprocess.py::engineer_features` |
| Output                    | Persist tidy dataset to `data/processed/training_data.csv`                     | `preprocess()`                    |

### 4. Machine Learning Flow

1. **Train/test split**: Chronological split (80/20, no shuffling) to respect temporal structure.
2. **Single production model**: `XGBRegressor` within a scikit-learn `Pipeline`.
3. **Preprocessing**: `ColumnTransformer` featuring:
   - Numeric branch → median imputer + standard scaling.
   - Categorical branch → most-frequent imputer + one-hot encoding.
4. **Training**: Executed via `src/ml/train.py` (CLI accessible through `python src\cli.py train`).
5. **Evaluation**: MAE, RMSE, R² (logged to `reports/training_metrics.json`).
6. **Persistence**: Pipeline serialised via `joblib` to `models/waste_forecast_model.pkl`.
7. **Serving**: Streamlit dashboard consumes processed dataset and optional model artefact; no batch scoring service implemented yet.

### 5. Visualization & Insights

- **Streamlit Dashboard** (`src/visualization/app.py`):
  - Waste KPIs, trend chart, zone summary table.
  - Weather section (avg temperature, cumulative rainfall, trend charts).
  - Folium map with zone centroids and waste intensity colouring.
- **Model telemetry**: Metrics surfaced via CLI stdout and stored JSON.
- **Extensibility**: Processed CSV can feed BI tools (e.g., Power BI, Tableau) manually.

### 6. Technology Stack

- Programming: Python 3.11
- Data Handling: Pandas, NumPy, SQLAlchemy, Pydantic
- Machine Learning: Scikit-learn, XGBoost, MLflow
- Visualization: Streamlit, Plotly, Folium, Power BI
- Orchestration: Prefect or Airflow (optional)
- Storage: CSV/Parquet for staging, SQLite/Postgres for analytics mart
- Version Control: GitHub + Git LFS (for large datasets)

### 7. Folder Responsibilities

- `src/data_pipeline/`: ingestion scripts, preprocessing, feature engineering.
- `src/ml/`: training pipelines, evaluation scripts, model registry helpers.
- `src/visualization/`: Streamlit app, Folium map builders, reporting utilities.
- `src/utils/`: shared helpers (config loading, logging).
- `notebooks/`: exploratory analysis, hypothesis testing, presentation-ready visuals.

### 8. Implementation Roadmap

1. Expand data coverage (weather for all zones, additional cities).
2. Add automated data quality checks (Great Expectations or pandas validation).
3. Introduce model comparison / hyperparameter search routine.
4. Automate scheduled preprocessing & training (Prefect/Airflow deployment).
5. Package dashboard & API for stakeholder access (Docker / cloud deployment).

Refer back to this document as you extend the system to keep architecture and code in sync.

