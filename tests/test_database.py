import tempfile
from pathlib import Path

import pandas as pd
import pytest
import requests

from src.database import (
    Config,
    append_rolling_csv,
    generate_demo_telemetry,
    parse_history,
    parse_live_sensor,
    read_rolling_csv,
    sync_sources,
)


def offline_config(path: Path) -> Config:
    return Config(
        firebase_database_url="",
        firebase_service_account_path="",
        firebase_id_token="",
        live_path="01_live_sensor",
        history_path="02_history",
        predictions_path="03_predictions",
        supabase_url="",
        supabase_key="",
        rolling_data_path=path,
        demo_mode=True,
        timeout_seconds=1,
    )


def test_live_scalar_payload():
    live = parse_live_sensor(
        {
            "device": "esp32-01",
            "temperature": 25.3,
            "humidity": 58.2,
            "status": True,
            "timestamp_ms": 1793471968000,
        }
    )
    assert live["device"] == "esp32-01"
    assert live["status"] is True
    assert live["temperature"] == 25.3


def test_live_nested_payload():
    live = parse_live_sensor(
        {
            "device": "esp32-nested",
            "temperature": {"value": 24.1, "timestamp_ms": 1793471968000},
            "humidity": {"value": 61},
            "status": {"value": "online"},
        }
    )
    assert live["temperature"] == 24.1
    assert live["humidity"] == 61
    assert live["status"] is True


def test_history_nested_and_duplicate_payload():
    payload = {
        "-a": {
            "temperature": 24,
            "humidity": 60,
            "status": True,
            "timestamp": 1793471968000,
        },
        "-b": {
            "temperature": 25,
            "humidity": 61,
            "status": True,
            "timestamp": 1793471968000,
        },
    }
    history = parse_history(payload)
    assert len(history) == 1
    assert history.iloc[0]["temperature"] == 25


def test_rolling_csv_deduplicates_by_timestamp():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rolling.csv"
        config = offline_config(path)
        frame = pd.DataFrame(
            {
                "timestamp": [
                    "2026-12-01T00:00:00Z",
                    "2026-12-01T00:05:00Z",
                ],
                "temperature": [24.0, 25.0],
                "humidity": [55.0, 56.0],
            }
        )
        assert append_rolling_csv(frame, config=config) == 2
        assert append_rolling_csv(frame, config=config) == 2
        assert len(read_rolling_csv(config=config)) == 2


def test_demo_fallback_uses_realistic_range():
    demo = generate_demo_telemetry(hours=12, interval_minutes=5, seed=7)
    assert len(demo) == 145
    assert demo["temperature"].between(-40, 85).all()
    assert demo["humidity"].between(0, 100).all()


def test_sync_without_credentials_returns_demo():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rolling.csv"
        config = offline_config(path)
        result = sync_sources(config=config)
        assert result.source == "demo"
        assert result.rolling_rows > 0


def test_sync_without_credentials_can_disable_demo():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rolling.csv"
        config = offline_config(path)
        config = Config(
            **{
                **config.__dict__,
                "demo_mode": False,
            }
        )
        result = sync_sources(config=config)
        assert result.source == "offline"
        assert result.rolling_rows == 0


def test_firebase_timeout_is_reported_as_demo(monkeypatch):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rolling.csv"
        config = offline_config(path)
        config = Config(
            **{
                **config.__dict__,
                "firebase_database_url": "https://example.invalid",
            }
        )

        def timed_out(*args, **kwargs):
            raise requests.Timeout("Firebase timed out")

        monkeypatch.setattr("src.database.fetch_firebase_node", timed_out)
        result = sync_sources(config=config)
        assert result.source == "demo"
        assert any("Firebase unavailable" in warning for warning in result.warnings)
