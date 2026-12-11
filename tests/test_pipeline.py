import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    forecast_telemetry,
    generate_advisory,
    sanitize_telemetry,
)


def make_frame(rows: int = 300, anomalies: bool = False) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2026-12-01", periods=rows, freq="5min", tz="UTC"
    )
    temperature = 24.0 + 2.0 * np.sin(np.arange(rows) / 18.0)
    humidity = 60.0 + 8.0 * np.cos(np.arange(rows) / 22.0)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature": temperature,
            "humidity": humidity,
            "device": "esp32-test",
            "status": True,
        }
    )
    if anomalies:
        frame.loc[20, "temperature"] = np.nan
        frame.loc[21, "temperature"] = 999.0
        frame.loc[22, "humidity"] = -5.0
        frame.loc[23, "humidity"] = 120.0
        frame.loc[24, "timestamp"] = pd.NaT
    return frame


def test_sanitizes_nan_range_duplicate_and_gap_values():
    frame = make_frame(anomalies=True)
    frame = pd.concat([frame, frame.iloc[[30]].copy()], ignore_index=True)

    result = sanitize_telemetry(frame, interval="5min")

    assert result.report.invalid_temperature_values >= 2
    assert result.report.invalid_humidity_values >= 2
    assert result.report.invalid_timestamp_rows >= 1
    assert result.report.duplicate_rows >= 1
    assert result.report.output_rows > 0
    assert result.frame["timestamp"].is_monotonic_increasing


def test_naive_flood_does_not_crash_and_reports_invalid_values():
    frame = make_frame(rows=20)
    frame["temperature"] = np.nan
    frame["humidity"] = np.nan

    result = sanitize_telemetry(frame, interval="5min")

    assert result.report.invalid_temperature_values == 20
    assert result.report.invalid_humidity_values == 20
    assert result.report.output_rows == 0


def test_duplicate_and_gap_imputation():
    frame = make_frame(rows=20)
    frame = pd.concat([frame, frame.iloc[[5]].copy()], ignore_index=True)
    frame = frame.drop(index=10)

    result = sanitize_telemetry(frame, interval="5min")

    assert result.report.duplicate_rows == 1
    assert result.report.imputed_gaps == 1


@pytest.mark.parametrize("horizon", [0, 7, 2.5, True, "many"])
def test_invalid_forecast_horizons_are_rejected(horizon):
    with pytest.raises(ValueError):
        forecast_telemetry(make_frame(), horizon_hours=horizon)


def test_float_horizon_string_is_converted_for_json_payloads():
    result = forecast_telemetry(make_frame(), horizon_hours=3.0)
    assert result.horizon_hours == 3


def test_cold_start_returns_unavailable_models():
    result = forecast_telemetry(make_frame(rows=10), horizon_hours=1)
    assert not all(model.available for model in result.models.values())
    assert result.warnings


def test_xgboost_and_lstm_have_bounded_predictions():
    result = forecast_telemetry(make_frame(rows=300), horizon_hours=1)
    assert result.models["xgboost"].available
    assert result.models["lstm"].available
    for model in result.models.values():
        for prediction in model.predictions.values():
            assert prediction.lower <= prediction.value <= prediction.upper


def test_gru_is_available_under_gru_key():
    result = forecast_telemetry(
        make_frame(rows=300),
        horizon_hours=1,
        recurrent_type="GRU",
    )
    assert "gru" in result.models
    assert result.models["gru"].available


def test_yyyy_mm_dd_timestamp_parsing():
    frame = pd.DataFrame(
        {
            "timestamp": [20240101, 20240102],
            "temperature": [20.0, 21.0],
            "humidity": [50.0, 52.0],
        }
    )
    result = sanitize_telemetry(frame, interval="1d")

    assert str(result.frame["timestamp"].iloc[0].date()) == "2024-01-01"


def test_hinglish_advisory_generation():
    result = forecast_telemetry(make_frame(rows=300), horizon_hours=1)
    english = generate_advisory(result, "English")
    hinglish = generate_advisory(result, "Hinglish")
    assert isinstance(english, str) and english
    assert isinstance(hinglish, str) and hinglish
