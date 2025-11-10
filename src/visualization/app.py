from __future__ import annotations

from pathlib import Path
import sys

import folium
import joblib
import pandas as pd
import streamlit as st


# Ensure project root modules (e.g., utils) are importable when launched via Streamlit
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from utils import paths


ZONE_COORDINATES = {
    # Delhi Municipal Corporation zones (approximate centroids)
    "Central": (28.6419, 77.2190),
    "City SP": (28.6604, 77.2058),
    "Civil Line": (28.6881, 77.2269),
    "Karol Bagh": (28.6510, 77.1890),
    "Keshavpuram": (28.7036, 77.1525),
    "Najafgarh": (28.6090, 76.9860),
    "Narela": (28.8525, 77.0910),
    "Rohini": (28.7437, 77.0926),
    "Shahdara North": (28.6850, 77.3020),
    "Shahdara South": (28.6610, 77.3120),
    "South": (28.5230, 77.2020),
    "West": (28.6355, 77.0690),
    # Mumbai wards (approximate centroids)
    "A": (18.9428, 72.8330),
    "B": (18.9600, 72.8225),
    "C": (18.9550, 72.8348),
    "D": (18.9695, 72.8110),
    "E": (18.9800, 72.8365),
    "F/N": (19.0035, 72.8395),
    "F/S": (19.0180, 72.8420),
    "G/N": (19.0320, 72.8380),
    "G/S": (19.0020, 72.8410),
    "H/E": (19.0560, 72.8420),
    "H/W": (19.0630, 72.8290),
    "K/E": (19.0950, 72.8750),
    "K/W": (19.1000, 72.8420),
    "P/N": (19.1700, 72.8440),
    "P/S": (19.1600, 72.8380),
    "R/C": (19.2100, 72.8480),
    "R/N": (19.2300, 72.8550),
    "R/S": (19.2200, 72.8400),
    "L": (19.1450, 72.8550),
    "M/E": (19.1700, 72.9390),
    "M/W": (19.1530, 72.9230),
    "N": (19.1900, 72.9700),
    "S": (19.2050, 72.8800),
    "T": (19.2300, 72.9900),
    # Extend with more wards/zones as data is added
}


def load_processed_data(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path, parse_dates=["date"])
    df["month_name"] = df["date"].dt.strftime("%b %Y")
    return df


def load_model(model_path: Path):
    if model_path.exists():
        return joblib.load(model_path)
    return None


def kpi_row(df: pd.DataFrame):
    total_waste = df["waste_tons"].sum()
    avg_waste_per_capita = df["waste_per_capita"].mean()
    peak_month = (
        df.groupby("month_name")["waste_tons"].sum().sort_values(ascending=False).index[0]
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Waste (tons)", f"{total_waste:,.1f}")
    col2.metric("Average Waste / Capita (kg)", f"{avg_waste_per_capita*1000:.2f}")
    col3.metric("Peak Month", peak_month)


def render_trend_chart(df: pd.DataFrame):
    trend = df.groupby("date")["waste_tons"].sum().reset_index()
    st.line_chart(trend, x="date", y="waste_tons", use_container_width=True)


def render_zone_table(df: pd.DataFrame):
    summary = (
        df.groupby("zone_id")[["waste_tons", "waste_per_capita", "population_density"]]
        .mean()
        .reset_index()
    )
    summary.rename(
        columns={
            "waste_tons": "Avg Waste (tons)",
            "waste_per_capita": "Waste / Capita (tons)",
            "population_density": "Pop Density (people/km²)",
        },
        inplace=True,
    )
    st.dataframe(summary, use_container_width=True)


def waste_color(value: float) -> str:
    if value < 15:
        return "green"
    if value < 20:
        return "orange"
    return "red"


def render_map(df: pd.DataFrame):
    latest = df.sort_values("date").groupby("zone_id").tail(1)
    coords = [coord for coord in latest["zone_id"].map(ZONE_COORDINATES.get) if coord]
    if coords:
        lat = sum(coord[0] for coord in coords) / len(coords)
        lon = sum(coord[1] for coord in coords) / len(coords)
        center = [lat, lon]
    else:
        center = [28.66, 77.15]

    m = folium.Map(location=center, zoom_start=11)
    for _, row in latest.iterrows():
        coords = ZONE_COORDINATES.get(row["zone_id"])
        if not coords:
            continue
        folium.CircleMarker(
            location=coords,
            radius=10,
            color=waste_color(row["waste_tons"]),
            fill=True,
            fill_opacity=0.7,
            popup=(
                f"Zone: {row['zone_id']}<br>"
                f"Waste: {row['waste_tons']:.1f} tons<br>"
                f"Population Density: {row['population_density']:.0f} ppl/km²"
            ),
        ).add_to(m)

    st.subheader("Geospatial Outlook")
    st.components.v1.html(m._repr_html_(), height=500)


def render_weather_section(df: pd.DataFrame):
    if not {"avg_temp_c", "precipitation_mm"}.issubset(df.columns):
        return

    weather = (
        df.loc[:, ["date", "avg_temp_c", "precipitation_mm"]]
        .dropna(subset=["avg_temp_c", "precipitation_mm"])
        .copy()
    )

    if weather.empty:
        st.info("Weather data is not available for the selected filters.")
        return

    avg_temp = weather["avg_temp_c"].mean()
    total_precip = weather["precipitation_mm"].sum()
    wettest_row = weather.loc[weather["precipitation_mm"].idxmax()]
    wettest_month = wettest_row["date"].strftime("%b %Y")
    wettest_amount = wettest_row["precipitation_mm"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Temperature (°C)", f"{avg_temp:.1f}")
    col2.metric("Total Rainfall (mm)", f"{total_precip:.1f}")
    col3.metric("Wettest Month", f"{wettest_month} · {wettest_amount:.1f} mm")

    st.subheader("Weather Trends")
    grouped = weather.groupby("date").agg(
        avg_temp_c=("avg_temp_c", "mean"),
        precipitation_mm=("precipitation_mm", "sum"),
    )

    st.line_chart(grouped["avg_temp_c"], use_container_width=True)
    st.bar_chart(grouped["precipitation_mm"], use_container_width=True)


def main():
    st.set_page_config(
        page_title="Smart Waste Management Analytics",
        layout="wide",
        page_icon="🗑️",
    )
    st.title("Smart Waste Management Analytics Dashboard")
    st.caption("Explore waste generation trends, forecasts, and zone insights.")

    dataset_path = paths.DATA_PROCESSED_DIR / "training_data.csv"
    model_path = paths.MODELS_DIR / "waste_forecast_model.pkl"

    if not dataset_path.exists():
        st.warning("Processed dataset not found. Run the preprocessing pipeline first.")
        return

    df = load_processed_data(dataset_path)
    model = load_model(model_path)

    with st.sidebar:
        st.header("Controls")
        zones = sorted(df["zone_id"].unique())
        selected_zones = st.multiselect("Zones", zones, default=zones)
        date_range = st.slider(
            "Date Range",
            value=(df["date"].min().to_pydatetime(), df["date"].max().to_pydatetime()),
        )

    mask = (df["zone_id"].isin(selected_zones)) & df["date"].between(*date_range)
    filtered = df.loc[mask].copy()

    kpi_row(filtered)
    st.subheader("Forecast Trend")
    render_trend_chart(filtered)

    render_weather_section(filtered)

    st.subheader("Zone Snapshot")
    render_zone_table(filtered)

    render_map(filtered)

    if model:
        st.sidebar.success("Forecast model loaded successfully.")
    else:
        st.sidebar.info("Train a model to enable predictions.")


if __name__ == "__main__":
    main()

