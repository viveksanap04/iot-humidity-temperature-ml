"""Firebase ingestion, rolling CSV persistence, Supabase CRUD, and demo fallback."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv


load_dotenv()
_CSV_LOCK = threading.RLock()
_MAX_ROLLING_ROWS = 100_000


@dataclass(frozen=True)
class Config:
    firebase_database_url: str
    firebase_service_account_path: str
    firebase_id_token: str
    live_path: str
    history_path: str
    predictions_path: str
    supabase_url: str
    supabase_key: str
    rolling_data_path: Path
    demo_mode: bool
    timeout_seconds: float


@dataclass(frozen=True)
class SyncResult:
    source: str
    live: dict[str, Any]
    new_history_rows: int
    rolling_rows: int
    supabase_rows_synced: int
    warnings: tuple[str, ...] = ()


def _setting(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value.strip()
    try:
        import streamlit as st

        current = st.secrets
        if name in current:
            value = current[name]
        elif name.lower() in current:
            value = current[name.lower()]
        else:
            return default
        return str(value).strip()
    except Exception:
        return default


def get_config() -> Config:
    try:
        timeout = float(_setting("DATABASE_TIMEOUT_SECONDS", "8"))
    except (TypeError, ValueError, OverflowError):
        timeout = 8.0
    if not math.isfinite(timeout):
        timeout = 8.0
    return Config(
        firebase_database_url=_setting("FIREBASE_DATABASE_URL").rstrip("/"),
        firebase_service_account_path=_setting("FIREBASE_SERVICE_ACCOUNT_PATH"),
        firebase_id_token=_setting("FIREBASE_DATABASE_ID_TOKEN"),
        live_path=_setting("FIREBASE_LIVE_PATH", "01_live_sensor").strip("/"),
        history_path=_setting("FIREBASE_HISTORY_PATH", "02_history").strip("/"),
        predictions_path=_setting(
            "FIREBASE_PREDICTIONS_PATH", "03_predictions"
        ).strip("/"),
        supabase_url=_setting("SUPABASE_URL").rstrip("/"),
        supabase_key=_setting("SUPABASE_KEY"),
        rolling_data_path=Path(
            _setting("ROLLING_DATA_PATH", "data/rolling_telemetry.csv")
        ),
        demo_mode=_setting("DEMO_MODE", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        },
        timeout_seconds=max(1.0, timeout),
    )


def has_firebase_config(config: Config) -> bool:
    return bool(config.firebase_database_url)


def has_supabase_config(config: Config) -> bool:
    return bool(config.supabase_url and config.supabase_key)


def _firebase_url(config: Config, path: str) -> str:
    escaped = "/".join(
        quote(part, safe="-_~") for part in path.split("/") if part
    )
    return f"{config.firebase_database_url}/{escaped}.json"


def fetch_firebase_node(
    config: Config, path: str, timeout_seconds: float | None = None
) -> dict[str, Any] | list[Any] | None:
    """Fetch one RTDB node with a short timeout and optional ID-token auth."""
    if not has_firebase_config(config):
        raise ValueError("Firebase is not configured.")
    headers = {"Accept": "application/json"}
    params: dict[str, str] = {}
    if config.firebase_id_token:
        params["auth"] = config.firebase_id_token
    response = requests.get(
        _firebase_url(config, path),
        headers=headers,
        params=params,
        timeout=timeout_seconds or config.timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    if payload is not None and not isinstance(payload, (dict, list)):
        raise ValueError(f"Unexpected Firebase payload at {path}.")
    return payload


def write_firebase_node(
    config: Config,
    path: str,
    payload: dict[str, Any],
    timeout_seconds: float | None = None,
) -> bool:
    """Safe optional write-back under 03_predictions only."""
    if not has_firebase_config(config):
        return False
    if path.strip("/") != config.predictions_path.strip("/"):
        raise PermissionError(
            "Prediction write-back is restricted to the configured "
            "03_predictions node."
        )
    params: dict[str, str] = {}
    if config.firebase_id_token:
        params["auth"] = config.firebase_id_token
    response = requests.put(
        _firebase_url(config, path),
        json=payload,
        params=params,
        timeout=timeout_seconds or config.timeout_seconds,
    )
    response.raise_for_status()
    return True


def _timestamp_ms(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (float, int)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        magnitude = abs(numeric)
        if 19_000_101 <= magnitude <= 20_991_231:
            parsed = pd.to_datetime(
                str(int(numeric)), format="%Y%m%d", utc=True, errors="coerce"
            )
            return None if pd.isna(parsed) else int(parsed.timestamp() * 1000)
        if magnitude < 1e11:
            numeric *= 1000.0
        return int(numeric)
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
        return _timestamp_ms(numeric)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(text, utc=True, errors="coerce")
        if pd.isna(parsed):
            return None
        return int(parsed.timestamp() * 1000)


def parse_live_sensor(payload: Any) -> dict[str, Any]:
    """Parse scalar or nested live payloads into a canonical reading."""
    if not isinstance(payload, dict):
        return {
            "timestamp": None,
            "device": "unknown",
            "status": None,
            "temperature": None,
            "humidity": None,
        }

    def unwrap(key: str) -> Any:
        value = payload.get(key)
        if isinstance(value, dict):
            for candidate in ("value", "reading", "current", "data"):
                if candidate in value:
                    return value[candidate]
            timestamp = value.get("timestamp") or value.get("timestamp_ms")
            return value
        return value

    timestamp_value = payload.get("timestamp")
    if timestamp_value is None:
        timestamp_value = payload.get("timestamp_ms")
    for key in ("timestamp", "temperature", "humidity", "status"):
        nested = payload.get(key)
        if isinstance(nested, dict) and timestamp_value is None:
            timestamp_value = nested.get("timestamp") or nested.get("timestamp_ms")

    temperature = unwrap("temperature")
    humidity = unwrap("humidity")
    status = unwrap("status")
    timestamp_ms = _timestamp_ms(timestamp_value)
    timestamp = (
        pd.to_datetime(timestamp_ms, unit="ms", utc=True).isoformat()
        if timestamp_ms is not None
        else None
    )
    if isinstance(status, str):
        status_value: bool | None
        normalized = status.strip().lower()
        if normalized in {"true", "online", "1", "on"}:
            status_value = True
        elif normalized in {"false", "offline", "0", "off"}:
            status_value = False
        else:
            status_value = None
    elif isinstance(status, bool):
        status_value = status
    else:
        status_value = None

    return {
        "timestamp": timestamp,
        "device": str(payload.get("device") or "unknown"),
        "status": status_value,
        "temperature": _safe_float(temperature),
        "humidity": _safe_float(humidity),
    }


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (dict, list)) or value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def parse_history(payload: Any) -> pd.DataFrame:
    """Normalize Firebase 02_history entries and nested scalar representations."""
    if not isinstance(payload, dict):
        if isinstance(payload, list):
            payload = {str(index): value for index, value in enumerate(payload)}
        else:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "device",
                    "status",
                    "temperature",
                    "humidity",
                ]
            )

    records: list[dict[str, Any]] = []
    for record_id, raw in payload.items():
        if not isinstance(raw, dict):
            continue
        timestamp_value = raw.get("timestamp")
        if timestamp_value is None:
            timestamp_value = raw.get("timestamp_ms")
        timestamp_ms = _timestamp_ms(timestamp_value)
        if timestamp_ms is None:
            timestamp = None
        else:
            timestamp = pd.to_datetime(
                timestamp_ms, unit="ms", utc=True
            ).isoformat()

        status = raw.get("status")
        if isinstance(status, str):
            normalized = status.strip().lower()
            status = normalized in {"true", "online", "1", "on"}
        elif not isinstance(status, bool):
            status = None
        records.append(
            {
                "record_id": str(record_id),
                "timestamp": timestamp,
                "device": str(raw.get("device") or "esp32-dht22-01"),
                "status": status,
                "temperature": _safe_float(raw.get("temperature")),
                "humidity": _safe_float(raw.get("humidity")),
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "record_id",
                "timestamp",
                "device",
                "status",
                "temperature",
                "humidity",
            ]
        )
    frame = frame.dropna(subset=["timestamp"])
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, errors="coerce"
    )
    frame = frame.dropna(subset=["timestamp"])
    frame = (
        frame.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    return frame


def generate_demo_telemetry(
    hours: int = 24,
    interval_minutes: int = 5,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate realistic, deterministic ESP32/DHT22-style telemetry."""
    if hours < 1:
        raise ValueError("hours must be at least 1.")
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be at least 1.")
    now = pd.Timestamp.now(tz="UTC").floor(f"{interval_minutes}min")
    count = int(hours * 60 / interval_minutes) + 1
    timestamps = pd.date_range(
        end=now, periods=count, freq=f"{interval_minutes}min"
    )
    rng = np.random.default_rng(seed)
    hours_from_midnight = timestamps.hour + timestamps.minute / 60.0
    temperature = (
        27.0
        - 3.5 * np_cosine(hours_from_midnight)
        + rng.normal(0.0, 0.28, count)
    )
    humidity = (
        68.0
        + 12.0 * np_cosine(hours_from_midnight)
        + rng.normal(0.0, 0.9, count)
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "device": "esp32-dht22-demo",
            "status": True,
            "temperature": temperature,
            "humidity": np.clip(humidity, 25.0, 95.0),
        }
    )


def np_cosine(hour_values: Any) -> Any:
    """Private dependency-free cosine shape: warmest at 15:00."""
    import numpy as np

    return np.cos((hour_values - 15.0) / 24.0 * 2.0 * np.pi)


def normalize_telemetry(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize columns and drop invalid/out-of-range sensor values."""
    if frame.empty:
        return pd.DataFrame(
            columns=["timestamp", "device", "status", "temperature", "humidity"]
        )
    normalized = pd.DataFrame(index=range(len(frame)))
    column_map = {
        str(column).strip().lower().replace("-", "_").replace(" ", "_"): column
        for column in frame.columns
    }
    timestamp_column = next(
        (column_map[name] for name in ("timestamp", "time", "datetime", "ts")
         if name in column_map),
        None,
    )
    temperature_column = next(
        (column_map[name] for name in ("temperature", "temperature_c", "temp")
         if name in column_map),
        None,
    )
    humidity_column = next(
        (column_map[name] for name in ("humidity", "humidity_pct", "rh")
         if name in column_map),
        None,
    )
    if timestamp_column is None or temperature_column is None or humidity_column is None:
        raise ValueError(
            "CSV must contain timestamp, temperature, and humidity columns."
        )
    timestamp_values = pd.to_datetime(
        frame[timestamp_column], utc=True, errors="coerce"
    )
    if pd.api.types.is_numeric_dtype(frame[timestamp_column]):
        numeric = pd.to_numeric(frame[timestamp_column], errors="coerce")
        if numeric.abs().median() >= 1e11:
            timestamp_values = pd.to_datetime(
                numeric, unit="ms", utc=True, errors="coerce"
            )
        elif numeric.abs().median() > 1e8:
            timestamp_values = pd.to_datetime(
                numeric, unit="s", utc=True, errors="coerce"
            )
    normalized["timestamp"] = timestamp_values
    normalized["device"] = (
        frame[column_map["device"]].astype(str)
        if "device" in column_map
        else "esp32-dht22-01"
    )
    normalized["status"] = (
        frame[column_map["status"]]
        if "status" in column_map
        else pd.NA
    )
    normalized["temperature"] = pd.to_numeric(
        frame[temperature_column], errors="coerce"
    )
    normalized["humidity"] = pd.to_numeric(
        frame[humidity_column], errors="coerce"
    )
    normalized = normalized.dropna(subset=["timestamp"])
    normalized = normalized.loc[
        normalized["temperature"].between(-40.0, 85.0)
        & normalized["humidity"].between(0.0, 100.0)
    ]
    normalized = (
        normalized.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    return normalized


def append_rolling_csv(
    frame: pd.DataFrame,
    rolling_path: str | Path | None = None,
    config: Config | None = None,
) -> int:
    """Append/deduplicate canonical rows in the rolling local cache."""
    active_config = config or get_config()
    path = Path(rolling_path or active_config.rolling_data_path)
    incoming = normalize_telemetry(frame)
    if incoming.empty:
        return 0
    with _CSV_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = pd.DataFrame(
            columns=["timestamp", "device", "status", "temperature", "humidity"]
        )
        if path.exists() and path.stat().st_size > 0:
            existing = normalize_telemetry(pd.read_csv(path))
        combined = pd.concat([existing, incoming], ignore_index=True)
        combined = normalize_telemetry(combined)
        combined = combined.tail(_MAX_ROLLING_ROWS)
        temporary = path.with_suffix(path.suffix + ".tmp")
        combined.to_csv(temporary, index=False)
        temporary.replace(path)
        return len(combined)


def bootstrap_rolling_csv(
    uploaded: pd.DataFrame,
    rolling_path: str | Path | None = None,
    config: Config | None = None,
) -> int:
    """Replace the rolling dataset with a normalized user export."""
    active_config = config or get_config()
    path = Path(rolling_path or active_config.rolling_data_path)
    normalized = normalize_telemetry(uploaded)
    if normalized.empty:
        raise ValueError("Uploaded dataset contains no valid telemetry rows.")
    with _CSV_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        normalized.to_csv(temporary, index=False)
        temporary.replace(path)
    return len(normalized)


def read_rolling_csv(
    rolling_path: str | Path | None = None,
    config: Config | None = None,
) -> pd.DataFrame:
    path = Path(rolling_path or (config or get_config()).rolling_data_path)
    if not path.exists():
        return pd.DataFrame(
            columns=["timestamp", "device", "status", "temperature", "humidity"]
        )
    return normalize_telemetry(pd.read_csv(path))


def get_supabase_client(config: Config | None = None) -> Any:
    active_config = config or get_config()
    if not has_supabase_config(active_config):
        return None
    try:
        from supabase import create_client
    except ImportError:
        return None
    return create_client(active_config.supabase_url, active_config.supabase_key)


def upsert_telemetry_supabase(
    frame: pd.DataFrame,
    config: Config | None = None,
) -> int:
    """Deduplicate and upsert timestamp-keyed telemetry with bounded payload size."""
    active_config = config or get_config()
    client = get_supabase_client(active_config)
    normalized = normalize_telemetry(frame)
    if client is None or normalized.empty:
        return 0
    rows: list[dict[str, Any]] = []
    for record in normalized.to_dict(orient="records"):
        timestamp = record["timestamp"]
        if hasattr(timestamp, "isoformat"):
            timestamp_text = timestamp.isoformat()
        else:
            timestamp_text = pd.Timestamp(timestamp, tz="UTC").isoformat()
        status = record["status"]
        if hasattr(status, "item"):
            status = status.item()
        rows.append(
            {
                "timestamp": timestamp_text,
                "device": str(record["device"]),
                "status": None if pd.isna(status) else bool(status),
                "temperature": float(record["temperature"]),
                "humidity": float(record["humidity"]),
                "source": "firebase",
            }
        )
    try:
        uploaded = 0
        for start in range(0, len(rows), 500):
            batch = rows[start : start + 500]
            client.table("telemetry_readings").upsert(
                batch, on_conflict="timestamp"
            ).execute()
            uploaded += len(batch)
        return uploaded
    except Exception as exc:
        raise RuntimeError(f"Supabase telemetry sync failed: {exc}") from exc


def upsert_forecast_supabase(
    forecast_run: dict[str, Any],
    points: Iterable[dict[str, Any]],
    config: Config | None = None,
) -> str | None:
    """Persist a forecast run and its temperature/humidity points."""
    active_config = config or get_config()
    client = get_supabase_client(active_config)
    if client is None:
        return None
    try:
        point_rows = list(points)
        result = client.rpc(
            "insert_forecast_run",
            {
                "p_forecast_run": forecast_run,
                "p_points": point_rows,
            },
        ).execute()
        if not result.data:
            raise RuntimeError("Supabase returned no forecast run identifier.")
        run_id = result.data
        if isinstance(run_id, list):
            run_id = run_id[0]
        if isinstance(run_id, dict):
            run_id = run_id.get("insert_forecast_run")
        return str(run_id) if run_id is not None else None
    except Exception as exc:
        raise RuntimeError(f"Supabase forecast sync failed: {exc}") from exc


def sync_sources(
    config: Config | None = None,
    live_payload: Any = None,
    history_payload: Any = None,
) -> SyncResult:
    """Poll Firebase, merge live/history, append the rolling CSV, and sync Supabase."""
    active_config = config or get_config()
    warnings: list[str] = []
    source = "firebase"

    if live_payload is None and history_payload is None:
        if not has_firebase_config(active_config):
            warnings.append("Firebase is not configured.")
            source = "demo" if active_config.demo_mode else "offline"
            live_payload = None
            history_payload = None
        else:
            try:
                live_payload = fetch_firebase_node(active_config, active_config.live_path)
                history_payload = fetch_firebase_node(
                    active_config, active_config.history_path
                )
            except (requests.RequestException, ValueError, KeyError) as exc:
                warnings.append(f"Firebase unavailable: {exc}")
                source = "demo" if active_config.demo_mode else "offline"
                live_payload = None
                history_payload = None

    if live_payload is None and history_payload is None:
        if source == "offline":
            live = parse_live_sensor(None)
            history = parse_history(None)
        else:
            live = parse_live_sensor(None)
            history = parse_history(None)
    else:
        live = parse_live_sensor(live_payload)
        history = parse_history(history_payload)

    if source == "offline":
        demo = generate_demo_telemetry(hours=24) if active_config.demo_mode else pd.DataFrame(
            columns=["timestamp", "device", "status", "temperature", "humidity"]
        )
        if not demo.empty:
            history = pd.concat([history, demo], ignore_index=True)
            history = normalize_telemetry(history)
            live = demo.iloc[-1].to_dict()
            live["timestamp"] = pd.Timestamp(live["timestamp"]).tz_convert("UTC").isoformat()

    elif source == "firebase" and live_payload is None and history_payload is None:
        source = "demo" if active_config.demo_mode else "offline"

    if source == "demo":
        demo = generate_demo_telemetry(hours=24)
        history = pd.concat([history, demo], ignore_index=True)
        history = normalize_telemetry(history)
        live = demo.iloc[-1].to_dict()
        live["timestamp"] = pd.Timestamp(live["timestamp"]).tz_convert("UTC").isoformat()

    existing = read_rolling_csv(config=active_config)
    combined = pd.concat([existing, history], ignore_index=True)
    live_row = pd.DataFrame(
        [{
            "timestamp": live.get("timestamp"),
            "device": live.get("device") or "unknown",
            "status": live.get("status"),
            "temperature": live.get("temperature"),
            "humidity": live.get("humidity"),
        }]
    )
    combined = pd.concat([combined, live_row], ignore_index=True)
    combined = normalize_telemetry(combined)
    before = read_rolling_csv(config=active_config)
    new_rows = len(combined) - len(before)
    rolling_count = append_rolling_csv(combined, config=active_config)

    supabase_count = 0
    if has_supabase_config(active_config):
        try:
            supabase_count = upsert_telemetry_supabase(combined, active_config)
        except RuntimeError as exc:
            warnings.append(str(exc))

    return SyncResult(
        source=source,
        live=live,
        new_history_rows=max(0, new_rows),
        rolling_rows=rolling_count,
        supabase_rows_synced=supabase_count,
        warnings=tuple(warnings),
    )
