## Smart Waste Management Analytics

An end-to-end analytics stack for forecasting municipal solid waste volumes. The project combines data engineering, feature enrichment, gradient-boosted modelling, and a Streamlit dashboard to support operational planning for city corporations (Delhi & Mumbai data provided).

---

### Architecture at a Glance

- **Data ingestion**: Preview CSVs for waste, population, and daily weather; CLI command can expand previews into monthly raw tables.
- **Processing pipeline**: Deterministic merge + feature engineering (population density, per-capita waste, seasonal flags, lagged signals with leakage-safe handling).
- **Modelling**: `XGBRegressor` embedded in a scikit-learn pipeline with full preprocessing and persisted artefacts.
- **Visualisation**: Streamlit app with KPIs, trend charts, geospatial view, and weather insights.

Refer to `docs/architecture.md` for diagrams and roadmap notes.

---

### Repository Layout

| Path | Purpose |
| --- | --- |
| `data/raw/` | Source CSVs (and generated raw tables). |
| `data/processed/` | Feature-complete modelling dataset (`training_data.csv`). |
| `models/` | Saved pipelines (`waste_forecast_model.pkl`). |
| `reports/` | Training metrics (`training_metrics.json`). |
| `src/data_pipeline/` | Ingestion + preprocessing code. |
| `src/ml/` | Training script and helpers. |
| `src/visualization/` | Streamlit dashboard. |
| `docs/` | Supplementary documentation. |

Sample artefacts are included so the dashboard works out-of-the-box.

---

### Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate          # use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
python src\cli.py --help
```

Key CLI commands:

| Command | Description |
| --- | --- |
| `python src\cli.py build-raw --start-month 2024-01 --end-month 2025-12` | Expand preview files into `data/raw/waste_records.csv` & `population.csv` (deduplicated). |
| `python src\cli.py preprocess` | Merge raw tables, attach weather, engineer features, and save `data/processed/training_data.csv`. |
| `python src\cli.py train` | Fit the XGBoost pipeline and write metrics/model artefacts. |

Default paths can be overridden via flags (see `--help` output).

---

### Streamlit Dashboard

```bash
python -m streamlit run src\visualization\app.py
```

Features:

- KPI row for waste totals, per-capita footprint, and peak month.
- Forecast trend chart (time series of waste tonnage).
- Weather section with average temperature, rainfall totals, and paired charts.
- Zone summary table and folium-based geospatial view.

If Streamlit reports missing data, run the CLI steps above first.

---

### Model Snapshot

Latest training metrics (`reports/training_metrics.json`):

```json
{
  "mae": 1.095,
  "rmse": 1.243,
  "r2": 0.887
}
```

The pipeline uses time-ordered splits, column transformers (scaling + one-hot encoding), and persists the fitted model via `joblib`.

---

### Extending the Project

- Replace the preview CSVs with municipal feeds or APIs for your region.
- Add weather coverage for additional zones and rerun `preprocess`.
- Enable MLflow tracking (already listed in `requirements.txt`) for experiment management.
- Package the CLI with Prefect/Airflow for scheduled runs.

Contributions are welcome—open an issue or submit a pull request with proposed enhancements.