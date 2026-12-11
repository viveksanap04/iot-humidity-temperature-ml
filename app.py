"""Streamlit dashboard for IoT temperature/humidity monitoring and forecasting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.database import (
    bootstrap_rolling_csv,
    get_config,
    read_rolling_csv,
    sync_sources,
    upsert_forecast_supabase,
    write_firebase_node,
)
from src.pipeline import (
    forecast_telemetry,
    generate_advisory,
    sanitize_telemetry,
)


st.set_page_config(
    page_title="IoT Weather Intelligence",
    page_icon="🌡️",
    layout="wide",
)


@st.cache_data(
    ttl="5m",
    max_entries=10,
    show_spinner="Loading rolling telemetry...",
)
def _load_initial_data() -> pd.DataFrame:
    rolling = read_rolling_csv()
    if not rolling.empty:
        return rolling

    phase_one = Path("datasets/phase_1_1day/raw/1day_dataFirebase.json")
    if phase_one.exists():
        try:
            payload = json.loads(phase_one.read_text(encoding="utf-8"))
            from src.database import parse_history

            history = parse_history(payload.get("02_history"))
            live = payload.get("01_live_sensor")
            if isinstance(live, dict):
                history["device"] = str(live.get("device") or "esp32-dht22-01")
            if not history.empty:
                bootstrap_rolling_csv(history)
                return read_rolling_csv()
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return pd.DataFrame(
        columns=["timestamp", "device", "status", "temperature", "humidity"]
    )


def _window_frame(frame: pd.DataFrame, window: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    normalized = frame.copy()
    normalized["timestamp"] = pd.to_datetime(
        normalized["timestamp"], utc=True, errors="coerce"
    )
    normalized = normalized.dropna(subset=["timestamp"])
    if window == "1D":
        cutoff = normalized["timestamp"].max() - pd.Timedelta(days=1)
        return normalized.loc[normalized["timestamp"] >= cutoff]
    if window == "7D":
        cutoff = normalized["timestamp"].max() - pd.Timedelta(days=7)
        return normalized.loc[normalized["timestamp"] >= cutoff]
    cutoff = normalized["timestamp"].max() - pd.Timedelta(days=30)
    return normalized.loc[normalized["timestamp"] >= cutoff]


def _display_timestamp(value: Any) -> str:
    parsed = pd.Timestamp(value)
    if pd.isna(parsed):
        return "Unknown"
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")


def _latest_status(frame: pd.DataFrame) -> tuple[bool, str]:
    if frame.empty:
        return False, "Unknown"
    latest = frame.sort_values("timestamp").iloc[-1]
    timestamp = pd.Timestamp(latest["timestamp"])
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    age_minutes = (
        pd.Timestamp.now(tz="UTC") - timestamp.tz_convert("UTC")
    ).total_seconds() / 60.0
    online = age_minutes <= 5.0
    status = latest.get("status")
    if isinstance(status, bool):
        online = online and status
    return online, _display_timestamp(timestamp)


def _trend_chart(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["temperature"],
            mode="lines",
            name="Temperature (°C)",
            line={"width": 2, "color": "#ef4444"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["humidity"],
            mode="lines",
            name="Humidity (%)",
            line={"width": 2, "color": "#3b82f6"},
            yaxis="y2",
        )
    )
    figure.update_layout(
        height=420,
        margin={"l": 40, "r": 40, "t": 30, "b": 40},
        legend={"orientation": "h", "y": 1.12},
        xaxis={"title": "Timestamp (UTC)"},
        yaxis={"title": "Temperature (°C)"},
        yaxis2={
            "title": "Humidity (%)",
            "overlaying": "y",
            "side": "right",
            "range": [0, 100],
        },
        hovermode="x unified",
    )
    return figure


def _forecast_chart(result: Any) -> go.Figure:
    figure = go.Figure()
    horizon_hours = result.horizon_hours
    labels = [f"+{horizon_hours}h"]

    colors = {
        "xgboost": ("#ef4444", "XGBoost"),
        "lstm": ("#8b5cf6", "PyTorch LSTM/GRU"),
    }
    for key, (color, name) in colors.items():
        model = result.models.get(key)
        if model is None or not model.available:
            continue
        prediction = model.predictions.get("temperature")
        if prediction is None:
            continue
        point = prediction.value
        lower = prediction.lower
        upper = prediction.upper
        values = [point]
        lowers = [lower]
        uppers = [upper]
        figure.add_trace(
            go.Scatter(
                x=labels,
                y=uppers,
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=labels,
                y=lowers,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(99,102,241,0.14)",
                name=f"{name} uncertainty",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=labels,
                y=values,
                mode="lines+markers",
                name=name,
                line={"width": 3, "color": color},
            )
        )
    figure.update_layout(
        height=380,
        margin={"l": 40, "r": 30, "t": 30, "b": 40},
        xaxis={"title": "Forecast horizon"},
        yaxis={"title": "Temperature (°C)"},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def _excel_safe_csv(frame: pd.DataFrame) -> bytes:
    output = BytesIO()
    frame.to_csv(output, index=False)
    return output.getvalue()


def _persist_forecast(result: Any, advisory: str) -> None:
    config = get_config()
    if not config.supabase_url or not config.supabase_key:
        return
    latest_timestamp = pd.Timestamp.now(tz="UTC").floor("5min").isoformat()
    model_names = ",".join(
        model.name
        for model in result.models.values()
        if model.available
    )
    persistence_key = (
        f"{latest_timestamp}|{result.window}|{result.horizon_hours}|{model_names}"
    )
    persisted_keys = st.session_state.setdefault("persisted_forecasts", set())
    if persistence_key in persisted_keys:
        return
    target_time = pd.Timestamp.now(tz="UTC") + pd.Timedelta(
        hours=result.horizon_hours
    )
    persisted = False
    warnings = st.session_state.setdefault("data_warnings", [])
    for model_key, model in result.models.items():
        if not model.available:
            continue
        run = {
            "model_name": model.name,
            "window_name": result.window,
            "horizon_hours": result.horizon_hours,
            "interval_seconds": 300,
            "history_points": result.history_points,
            "rmse_temperature": model.metrics.get("temperature", {}).get("rmse"),
            "mae_temperature": model.metrics.get("temperature", {}).get("mae"),
            "rmse_humidity": model.metrics.get("humidity", {}).get("rmse"),
            "mae_humidity": model.metrics.get("humidity", {}).get("mae"),
            "advisory": advisory,
        }
        points = []
        for target_name, prediction in model.predictions.items():
            points.append(
                {
                    "target_timestamp": target_time.isoformat(),
                    "target_name": target_name,
                    "predicted_value": prediction.value,
                    "lower_bound": prediction.lower,
                    "upper_bound": prediction.upper,
                }
            )
        try:
            upsert_forecast_supabase(run, points)
            persisted = True
        except RuntimeError as exc:
            warnings.append(str(exc))
    if persisted:
        persisted_keys.add(persistence_key)


if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.rolling = _load_initial_data()
    st.session_state.sync_warnings = []

with st.sidebar:
    st.header("Controls")
    language = st.radio(
        "Language",
        options=["English", "Hinglish"],
        horizontal=True,
    )
    window = st.radio(
        "History window",
        options=["1D", "7D", "All Available"],
        horizontal=True,
    )
    horizon = st.slider("Forecast horizon", 1, 6, 3)
    recurrent = st.selectbox("Recurrent model", ["LSTM", "GRU"])
    humidity_threshold = st.slider("Humidity warning (%)", 50, 100, 85)
    temperature_threshold = st.slider(
        "Temperature warning (°C)", 20.0, 45.0, 32.0, 0.5
    )
    auto_refresh = st.toggle("Auto-refresh every 30 seconds", value=False)
    sync_now = st.button("Sync live data", type="primary", width="stretch")
    st.divider()
    uploaded = st.file_uploader(
        "Bootstrap CSV / JSON",
        type=["csv", "json"],
        help="CSV requires timestamp, temperature, and humidity columns.",
    )

if uploaded is not None:
    try:
        if uploaded.name.lower().endswith(".csv"):
            uploaded_frame = pd.read_csv(uploaded)
        else:
            uploaded_payload = json.load(uploaded)
            if isinstance(uploaded_payload, dict) and "02_history" in uploaded_payload:
                from src.database import parse_history

                uploaded_frame = parse_history(uploaded_payload["02_history"])
            elif isinstance(uploaded_payload, list):
                uploaded_frame = pd.DataFrame(uploaded_payload)
            else:
                uploaded_frame = pd.DataFrame(uploaded_payload)
        uploaded_count = bootstrap_rolling_csv(uploaded_frame)
        st.session_state.rolling = read_rolling_csv()
        st.toast(f"Bootstrapped {uploaded_count} valid readings.")
    except (ValueError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        st.sidebar.error(f"Upload failed: {exc}")

if auto_refresh:
    try:
        from streamlit_autorefresh import st_autorefresh
        refreshed = st_autorefresh(
            interval=30_000,
            key="iot_auto_refresh",
        )
        if refreshed:
            try:
                sync_result = sync_sources()
                st.session_state.rolling = read_rolling_csv()
                st.session_state.sync_warnings = list(sync_result.warnings)
            except (RuntimeError, ValueError, OSError, pd.errors.ParserError) as exc:
                st.session_state.sync_warnings = [f"Sync failed: {exc}"]
    except ImportError:
        st.sidebar.warning(
            "Install streamlit-autorefresh to enable timed polling."
        )

if sync_now:
    try:
        with st.spinner("Syncing live telemetry..."):
            sync_result = sync_sources()
            st.session_state.rolling = read_rolling_csv()
            st.session_state.sync_warnings = list(sync_result.warnings)
        st.toast(
            f"{sync_result.source.title()} sync: "
            f"{sync_result.new_history_rows} new rows"
        )
    except (RuntimeError, ValueError, OSError, pd.errors.ParserError) as exc:
        st.session_state.sync_warnings = [f"Sync failed: {exc}"]

if st.session_state.sync_warnings:
    for warning in st.session_state.sync_warnings:
        st.warning(warning)
if st.session_state.get("data_warnings"):
    for warning in st.session_state["data_warnings"]:
        st.warning(warning)

rolling = st.session_state.rolling
if rolling.empty:
    try:
        with st.spinner("Loading available telemetry..."):
            sync_result = sync_sources()
            st.session_state.rolling = read_rolling_csv()
            rolling = st.session_state.rolling
            st.session_state.sync_warnings = list(sync_result.warnings)
    except (RuntimeError, ValueError, OSError, pd.errors.ParserError) as exc:
        st.session_state.sync_warnings = [f"Sync failed: {exc}"]

st.title("ESP32 Weather Intelligence")
st.caption(
    "Firebase Realtime Database → rolling telemetry → XGBoost/LSTM/GRU forecasting"
)

if rolling.empty:
    st.error("No telemetry is available. Upload a CSV or enable demo mode.")
    st.stop()

rolling = rolling.copy()
rolling["timestamp"] = pd.to_datetime(
    rolling["timestamp"], utc=True, errors="coerce"
)
rolling = rolling.dropna(subset=["timestamp"]).sort_values("timestamp")

cleaned = sanitize_telemetry(rolling, interval="5min")
cleaned_frame = cleaned.frame
window_label = "1D" if window == "1D" else "7D" if window == "7D" else "ALL"
window_frame = _window_frame(cleaned_frame, window_label)

online, latest_seen = _latest_status(rolling)
latest = rolling.iloc[-1]
temperature = float(latest["temperature"])
humidity = float(latest["humidity"])

from src.pipeline import dew_point_c, heat_index_c

dew_point = float(dew_point_c(temperature, humidity))
heat_index = float(heat_index_c(temperature, humidity))

kpi_columns = st.columns(5)
with kpi_columns[0]:
    st.metric("Temperature", f"{temperature:.1f} °C")
with kpi_columns[1]:
    st.metric("Humidity", f"{humidity:.1f} %")
with kpi_columns[2]:
    st.metric("Dew Point", f"{dew_point:.1f} °C")
with kpi_columns[3]:
    st.metric("Heat Index", f"{heat_index:.1f} °C")
with kpi_columns[4]:
    st.metric("Device", "Online" if online else "Offline", latest_seen)

st.subheader("Telemetry trends")
st.plotly_chart(_trend_chart(window_frame), width="stretch")

st.download_button(
    "Download rolling CSV",
    data=_excel_safe_csv(rolling),
    file_name="rolling_telemetry.csv",
    mime="text/csv",
)

with st.expander("Sanitization report", expanded=False):
    report = cleaned.report
    metric_columns = st.columns(5)
    metric_columns[0].metric("Input rows", report.input_rows)
    metric_columns[1].metric("Invalid humidity", report.invalid_humidity_values)
    metric_columns[2].metric("Invalid temperature", report.invalid_temperature_values)
    metric_columns[3].metric("Duplicate timestamps", report.duplicate_rows)
    metric_columns[4].metric("Imputed gaps", report.source_gap_intervals)
    st.caption(
        f"Re-sampled to {report.interval}; cleaned output has "
        f"{report.output_rows} rows."
    )

st.subheader("Forecast comparison")
@st.cache_data(
    ttl="5m",
    max_entries=20,
    show_spinner="Training forecast models...",
)
def _forecast_cached(
    frame: pd.DataFrame,
    forecast_horizon: int,
    forecast_window: str,
    recurrent_type: str,
) -> Any:
    return forecast_telemetry(
        frame,
        horizon_hours=forecast_horizon,
        window=forecast_window,
        recurrent_type=recurrent_type,
    )


try:
    with st.spinner("Training forecast models..."):
        forecast = _forecast_cached(
            rolling,
            horizon,
            window_label,
            recurrent,
        )
except (TypeError, ValueError, RuntimeError, MemoryError) as exc:
    st.error(f"Forecast unavailable: {exc}")
    st.stop()

for warning in forecast.warnings:
    st.info(warning)

model_columns = st.columns(2)
for column, (key, title) in zip(
    model_columns,
    [
        ("xgboost", "XGBoost"),
        (recurrent.lower(), f"PyTorch {recurrent}"),
    ],
):
    model = forecast.models.get(key)
    with column:
        st.markdown(f"**{title}**")
        if model is None or not model.available:
            st.warning(model.reason if model else "Model unavailable.")
            continue
        temperature_prediction = model.predictions["temperature"]
        humidity_prediction = model.predictions["humidity"]
        st.metric(
            f"+{horizon}h temperature",
            f"{temperature_prediction.value:.1f} °C",
            help=(
                f"90% residual bound: {temperature_prediction.lower:.1f} to "
                f"{temperature_prediction.upper:.1f} °C"
            ),
        )
        st.metric(
            f"+{horizon}h humidity",
            f"{humidity_prediction.value:.1f} %",
            help=(
                f"90% residual bound: {humidity_prediction.lower:.1f} to "
                f"{humidity_prediction.upper:.1f} %"
            ),
        )
        metrics = model.metrics
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Target": "Temperature",
                        "RMSE": metrics["temperature"]["rmse"],
                        "MAE": metrics["temperature"]["mae"],
                    },
                    {
                        "Target": "Humidity",
                        "RMSE": metrics["humidity"]["rmse"],
                        "MAE": metrics["humidity"]["mae"],
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        if model.drivers:
            st.caption("Top drivers: " + "; ".join(model.drivers))

st.plotly_chart(_forecast_chart(forecast), width="stretch")

advisory_language = "Hinglish" if language == "Hinglish" else "English"
advisory = generate_advisory(
    forecast,
    language=advisory_language,
    humidity_threshold_pct=float(humidity_threshold),
    temperature_threshold_c=float(temperature_threshold),
)
if advisory_language == "Hinglish":
    st.subheader("Hinglish Advisory")
else:
    st.subheader("Advisory")
st.info(advisory)

_persist_forecast(forecast, advisory)
