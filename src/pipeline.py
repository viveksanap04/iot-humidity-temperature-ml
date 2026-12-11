"""Telemetry cleaning, weather metrics, and lightweight multi-horizon forecasts.

Pipeline:
    raw DataFrame → sanitize → resample to 5-min grid → train XGBoost + LSTM/GRU
    → produce point forecasts with confidence intervals → generate advisory text.

Design goals:
    - Zero-cost: CPU-only, no GPU, no external APIs.
    - Defensive: graceful degradation when data is too short, with explicit reasons.
    - Thread-safe: torch training is guarded by a lock for concurrent workers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Maps canonical field names to accepted column aliases (case-insensitive).
# This lets the module work with heterogeneous sensor feeds without renaming.
_COLUMN_ALIASES = {
    "timestamp": ("timestamp", "time", "datetime", "ts"),
    "temperature": ("temperature", "temperature_c", "temp", "temp_c"),
    "humidity": ("humidity", "humidity_pct", "relative_humidity", "rh"),
    "device": ("device", "device_id"),
    "status": ("status", "online"),
}

# All internal modeling operates on this fixed cadence.
_MODEL_INTERVAL = "5min"

# Safety cap: if resampling would produce more than this many points,
# we bump the interval to 5 min to avoid memory blowup on long histories.
_MAX_SANITIZED_POINTS = 100_000

# Global lock: torch.set_num_threads is process-wide, so concurrent
# forecast_telemetry calls (e.g. in a FastAPI worker pool) must serialize
# around the training block to avoid stomping on each other's thread count.
_TORCH_TRAIN_LOCK = threading.Lock()

# Window presets: (display_name, sequence_length_for_recurrent, lags_for_xgboost)
#   - "1D"  → last 24 h, short sequences, fewer lags (faster training)
#   - "7D"  → last 7 d, medium sequences, more lags
#   - "ALL" → last 30 d, longest sequences, most lags (best accuracy, slowest)
_WINDOWS = {
    "1d": ("1D", 12, (1, 3, 6, 12)),
    "7d": ("7D", 36, (1, 3, 6, 12, 24, 72)),
    "all": ("ALL", 72, (1, 3, 6, 12, 24, 72, 144)),
}


# ---------------------------------------------------------------------------
# Data classes (immutable result containers)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SanitizationReport:
    """Per-category counts of anomalies detected and repaired during cleaning."""
    input_rows: int
    output_rows: int
    invalid_timestamp_rows: int = 0
    invalid_temperature_values: int = 0
    invalid_humidity_values: int = 0
    impossible_temperature_jumps: int = 0
    flatline_rows: int = 0
    duplicate_rows: int = 0
    imputed_gaps: int = 0
    source_gap_intervals: int = 0
    interval: str = ""

    @property
    def anomalies_repaired(self) -> int:
        """Total repair events. One row may count in multiple categories
        (e.g. a flatline row that also had an out-of-range value)."""
        return (
            self.invalid_timestamp_rows
            + self.invalid_temperature_values
            + self.invalid_humidity_values
            + self.impossible_temperature_jumps
            + self.flatline_rows
        )


@dataclass(frozen=True)
class SanitizationResult:
    """Cleaned DataFrame + the report describing what was fixed."""
    frame: pd.DataFrame
    report: SanitizationReport


@dataclass(frozen=True)
class SensorPrediction:
    """A single point forecast with a confidence interval [lower, upper]."""
    value: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ModelForecast:
    """Full output of one forecasting model.

    available=False means the model couldn't be trained (insufficient data);
    `reason` explains why. `drivers` are human-readable feature explanations.
    """
    name: str
    available: bool
    predictions: dict[str, SensorPrediction] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    drivers: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class ForecastResult:
    """Top-level result returned by forecast_telemetry."""
    horizon_hours: int
    window: str
    interval: str
    history_points: int
    sanitization: SanitizationReport
    models: dict[str, ModelForecast]
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Utility: column mapping
# ---------------------------------------------------------------------------

def _column_map(columns: Any) -> dict[str, Any]:
    """Resolve canonical column names from the input DataFrame's headers.

    Normalizes case, hyphens, and spaces, then matches against known aliases.
    Raises ValueError if any required column (timestamp, temperature, humidity)
    is not found.
    """
    normalized = {
        str(column).strip().lower().replace("-", "_").replace(" ", "_"): column
        for column in columns
    }
    found: dict[str, Any] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                found[canonical] = normalized[alias]
                break
    missing = {"timestamp", "temperature", "humidity"} - found.keys()
    if missing:
        raise ValueError(
            "Telemetry data is missing required columns: "
            + ", ".join(sorted(missing))
        )
    return found


# ---------------------------------------------------------------------------
# Utility: timestamp parsing
# ---------------------------------------------------------------------------

def _parse_timestamps(values: pd.Series) -> pd.Series:
    """Convert a mixed-type timestamp column to UTC datetime64.

    Handles three input formats:
      1. Already datetime64 → just ensure UTC.
      2. Numeric → auto-detect unit:
         - Magnitude in [19000101, 20991231] → YYYYMMDD integer (e.g. 20240101).
         - Magnitude >= 1e11 → milliseconds since epoch.
         - Otherwise → seconds since epoch.
      3. Text → pd.to_datetime with coercion (unparseable → NaT).
    """
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return pd.to_datetime(values, utc=True, errors="coerce")

    numeric = pd.to_numeric(values, errors="coerce")
    numeric_mask = numeric.notna() & values.notna()
    parsed = pd.Series(
        pd.NaT, index=values.index, dtype="datetime64[ns, UTC]"
    )
    if numeric_mask.any():
        magnitude = float(numeric[numeric_mask].abs().median())
        # Guard against YYYYMMDD integers being misread as epoch seconds.
        if 19_000_101 <= magnitude <= 20_991_231:
            parsed.loc[numeric_mask] = pd.to_datetime(
                numeric.loc[numeric_mask].astype("int64").astype(str),
                format="%Y%m%d",
                utc=True,
                errors="coerce",
            )
        else:
            unit = "ms" if magnitude >= 1e11 else "s"
            parsed.loc[numeric_mask] = pd.to_datetime(
                numeric.loc[numeric_mask], unit=unit, utc=True, errors="coerce"
            )
    text_mask = values.notna() & ~numeric_mask
    if text_mask.any():
        parsed.loc[text_mask] = pd.to_datetime(
            values.loc[text_mask], utc=True, errors="coerce"
        )
    return parsed


# ---------------------------------------------------------------------------
# Utility: interval inference
# ---------------------------------------------------------------------------

def _infer_interval(timestamps: pd.Series) -> pd.Timedelta:
    """Estimate the native sampling interval from the median positive diff.

    Falls back to 5 min if fewer than 2 timestamps exist.
    """
    differences = timestamps.sort_values().diff().dropna()
    differences = differences[differences > pd.Timedelta(0)]
    if differences.empty:
        return pd.Timedelta(minutes=5)

    seconds = float(differences.dt.total_seconds().median())
    return pd.to_timedelta(max(1.0, seconds), unit="s")


# ---------------------------------------------------------------------------
# Utility: flatline detection
# ---------------------------------------------------------------------------

def _flatline_mask(
    frame: pd.DataFrame, column: str, duration: pd.Timedelta
) -> pd.Series:
    """Return a boolean mask for rows belonging to a 'stuck sensor' flatline.

    A flatline is a contiguous run where the column value is identical
    for at least `duration`. The gap tolerance is 20 min (4× the 5-min
    model interval) so a single missed tick doesn't break the chain.

    Uses a cumsum-of-changes trick to label contiguous groups without
    an explicit loop.
    """
    valid = frame[column].notna()
    elapsed = frame["timestamp"].diff()
    # A row is part of a flatline if:
    #   - its value equals the previous row's value,
    #   - both rows have valid (non-NaN) readings,
    #   - the time gap is ≤ 20 min (tolerates one missed 5-min tick).
    same_reading = (
        frame[column].eq(frame[column].shift())
        & valid
        & valid.shift(fill_value=False)
        & (elapsed <= pd.Timedelta(minutes=20))
    )
    # Each time `same_reading` is False, we start a new group.
    groups = (~same_reading).cumsum()
    # For each group, check if it spans at least `duration` and has >1 row.
    grouped = frame.loc[valid].groupby(groups[valid])["timestamp"].agg(
        ["min", "max", "size"]
    )
    long_groups = grouped.index[
        (grouped["max"] - grouped["min"] >= duration) & (grouped["size"] > 1)
    ]
    return valid & groups.isin(long_groups)


def _derive_interval(
    timestamps: pd.Series, requested_interval: str | None
) -> pd.Timedelta:
    """Return the resampling interval: inferred from data or user-specified."""
    if requested_interval is None:
        return _infer_interval(timestamps)
    normalized_interval = str(requested_interval).strip()
    normalized_interval = (
        normalized_interval[:-1] + "D"
        if normalized_interval.lower().endswith("d")
        else normalized_interval
    )
    interval = pd.Timedelta(normalized_interval)
    if interval <= pd.Timedelta(0):
        raise ValueError("interval must be a positive pandas duration.")
    return interval


def _count_source_gaps(
    timestamps: pd.Series, source_interval: pd.Timedelta
) -> int:
    """Count how many expected source-interval slots have no data.

    Useful for reporting: if the sensor should tick every 5 min but we
    only see 80% of ticks, this returns the number of missing slots.
    """
    start = timestamps.min().floor(source_interval)
    end = timestamps.max().floor(source_interval)
    expected = int((end - start) / source_interval) + 1
    observed = timestamps.dt.floor(source_interval).nunique()
    return max(0, expected - observed)


# ---------------------------------------------------------------------------
# Weather metric formulas
# ---------------------------------------------------------------------------

def dew_point_c(temperature_c: Any, humidity_pct: Any) -> Any:
    """Dew point in °C via the Magnus-Tetens approximation.

    Formula: Td = (b·α) / (a − α)
    where α = ln(RH/100) + (a·T)/(b+T), a=17.625, b=243.04.

    Clamps RH to [1e-6, 100] to avoid log(0).
    """
    temperature = np.asarray(temperature_c, dtype=float)
    humidity = np.asarray(humidity_pct, dtype=float)
    safe_humidity = np.clip(humidity, 1e-6, 100.0)
    alpha = np.log(safe_humidity / 100.0) + (
        17.625 * temperature / (243.04 + temperature)
    )
    result = 243.04 * alpha / (17.625 - alpha)
    if result.ndim == 0:
        return float(result)
    return result


def heat_index_c(temperature_c: Any, humidity_pct: Any) -> Any:
    """Apparent heat index in °C using NOAA's Steadman/Rothfusz regression.

    - Below 80 °F (≈26.7 °C): uses the simpler Steadman formula.
    - 80–112 °F: full 9-term polynomial with low/high-humidity corrections.
    - Input/output are in Celsius; internally converts to/from Fahrenheit.
    """
    temperature = np.asarray(temperature_c, dtype=float)
    humidity = np.asarray(humidity_pct, dtype=float)
    temp_f = temperature * 9.0 / 5.0 + 32.0
    # Steadman (low-temp branch)
    hi_f = 0.5 * (
        temp_f + 61.0 + (temp_f - 68.0) * 1.2 + humidity * 0.094
    )
    # Rothfusz 9-term polynomial (high-temp branch)
    regression_f = (
        -42.379
        + 2.04901523 * temp_f
        + 10.14333127 * humidity
        - 0.22475541 * temp_f * humidity
        - 0.00683783 * temp_f**2
        - 0.05481717 * humidity**2
        + 0.00122874 * temp_f**2 * humidity
        + 0.00085282 * temp_f * humidity**2
        - 0.00000199 * temp_f**2 * humidity**2
    )
    # NOAA correction: reduce HI when RH < 13% and 80–112 °F
    low_humidity = (humidity < 13.0) & (temp_f >= 80.0) & (temp_f <= 112.0)
    regression_f = regression_f - (
        ((13.0 - humidity) / 4.0)
        * np.sqrt(np.maximum(0.0, (17.0 - np.abs(temp_f - 95.0)) / 17.0))
        * low_humidity
    )
    # NOAA correction: increase HI when RH > 85% and 80–87 °F
    high_humidity = (humidity > 85.0) & (temp_f >= 80.0) & (temp_f <= 87.0)
    regression_f = regression_f + (
        ((humidity - 85.0) / 10.0)
        * ((87.0 - temp_f) / 5.0)
        * high_humidity
    )
    result = np.where(temp_f < 80.0, hi_f, regression_f)
    result = (result - 32.0) * 5.0 / 9.0
    if result.ndim == 0:
        return float(result)
    return result


# ---------------------------------------------------------------------------
# Main sanitization pipeline
# ---------------------------------------------------------------------------

def sanitize_telemetry(
    data: pd.DataFrame,
    interval: str | None = None,
    flatline_duration: str = "30min",
) -> SanitizationResult:
    """Clean sensor rows, regularize timestamps, and interpolate missing slots.

    Pipeline order matters:
      1. Parse & validate columns
      2. Drop unparseable timestamps
      3. Flag out-of-range values → NaN
      4. Deduplicate (same timestamp → mean)
      5. Flag impossible jumps → NaN
      6. Flag flatlines → NaN
      7. Resample to regular grid
      8. Interpolate internal gaps
      9. Add derived columns (dew point, heat index)
    """
    if data.empty:
        raise ValueError("Telemetry data is empty.")

    # --- Step 1: Map columns and parse types ---
    columns = _column_map(data.columns)
    frame = pd.DataFrame(index=range(len(data)))
    frame["timestamp"] = _parse_timestamps(
        data[columns["timestamp"]].reset_index(drop=True)
    )
    frame["temperature"] = pd.to_numeric(
        data[columns["temperature"]].reset_index(drop=True), errors="coerce"
    )
    frame["humidity"] = pd.to_numeric(
        data[columns["humidity"]].reset_index(drop=True), errors="coerce"
    )
    frame["device"] = (
        data[columns["device"]].reset_index(drop=True)
        if "device" in columns
        else "unknown"
    )
    frame["status"] = (
        data[columns["status"]].reset_index(drop=True)
        if "status" in columns
        else pd.NA
    )

    # --- Step 2: Drop rows with invalid timestamps ---
    input_rows = len(frame)
    invalid_timestamps = int(frame["timestamp"].isna().sum())
    frame = frame.loc[frame["timestamp"].notna()].copy()
    if frame.empty:
        raise ValueError("No telemetry rows have a valid timestamp.")
    frame = frame.sort_values("timestamp").reset_index(drop=True)

    # --- Step 3: Flag physically impossible values as NaN ---
    # Temperature: outside [−40, 85] °C is not a real ambient reading.
    # Humidity: outside [0, 100] % is impossible.
    invalid_temperature = (
        ~np.isfinite(frame["temperature"])
        | (frame["temperature"] < -40.0)
        | (frame["temperature"] > 85.0)
    )
    invalid_humidity = (
        ~np.isfinite(frame["humidity"])
        | (frame["humidity"] < 0.0)
        | (frame["humidity"] > 100.0)
    )
    invalid_temperature_count = int(invalid_temperature.sum())
    invalid_humidity_count = int(invalid_humidity.sum())
    frame.loc[invalid_temperature, "temperature"] = np.nan
    frame.loc[invalid_humidity, "humidity"] = np.nan

    # --- Step 4: Deduplicate same-timestamp rows (average readings) ---
    duplicate_rows = int(frame["timestamp"].duplicated(keep="first").sum())
    frame = (
        frame.groupby("timestamp", as_index=False, sort=True)
        .agg(
            temperature=("temperature", "mean"),
            humidity=("humidity", "mean"),
            device=("device", "last"),
            status=("status", "last"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # --- Step 5: Flag impossible temperature jumps ---
    # A real sensor can change at most ~0.5 °C/min under normal conditions.
    # We allow 1.5 °C as an absolute floor (for very short intervals) and
    # scale linearly with gap duration. Only applied to gaps ≤ 10 min
    # (larger gaps may legitimately have big changes).
    differences = frame["timestamp"].diff()
    jump_limit = np.maximum(
        1.5,
        0.5 * differences.dt.total_seconds().fillna(0.0) / 60.0,
    )
    impossible_jump = (
        frame["temperature"].diff().abs().to_numpy() > jump_limit
    ) & (differences <= pd.Timedelta(minutes=10)).to_numpy()
    impossible_jump_count = int(impossible_jump.sum())
    frame.loc[impossible_jump, "temperature"] = np.nan

    # --- Step 6: Flag flatlines (stuck sensor) ---
    # A sensor reporting the exact same value for ≥ 30 min is almost
    # certainly stuck. We detect flatlines independently for temperature
    # and humidity, then NaN both columns where either is flagged.
    flatline_window = pd.Timedelta(flatline_duration)
    if flatline_window <= pd.Timedelta(0):
        raise ValueError("flatline_duration must be positive.")
    flatline_temperature = _flatline_mask(frame, "temperature", flatline_window)
    flatline_humidity = _flatline_mask(frame, "humidity", flatline_window)
    flatline_count = int((flatline_temperature | flatline_humidity).sum())
    frame.loc[flatline_temperature, "temperature"] = np.nan
    frame.loc[flatline_humidity, "humidity"] = np.nan

    # --- Step 7: Resample to a regular grid ---
    # If the user didn't specify an interval, infer it from the data.
    # If the projected point count exceeds _MAX_SANITIZED_POINTS,
    # bump to at least 5 min to keep memory bounded.
    source_interval = _infer_interval(frame["timestamp"])
    source_gap_intervals = _count_source_gaps(
        frame["timestamp"], source_interval
    )
    inferred_interval = _derive_interval(frame["timestamp"], interval)
    if interval is None:
        elapsed = (frame["timestamp"].max() - frame["timestamp"].min()).total_seconds()
        projected_points = elapsed / inferred_interval.total_seconds() + 1
        if projected_points > _MAX_SANITIZED_POINTS:
            inferred_interval = max(inferred_interval, pd.Timedelta(_MODEL_INTERVAL))
    frequency = f"{inferred_interval.total_seconds():g}s"
    aggregated = frame.set_index("timestamp").resample(frequency).agg(
        {
            "temperature": "mean",
            "humidity": "mean",
            "device": "last",
            "status": "last",
        }
    )

    # --- Step 8: Interpolate internal gaps ---
    # Count fully-empty slots before reindexing (these are true gaps,
    # not just NaN values that will be filled by interpolation).
    imputed_gaps = int(
        aggregated[["temperature", "humidity"]].isna().all(axis=1).sum()
    )
    # Build a complete date range so every slot exists, then fill.
    full_index = pd.date_range(
        start=aggregated.index.min(),
        end=aggregated.index.max(),
        freq=frequency,
        tz="UTC",
    )
    aggregated = aggregated.reindex(full_index)
    # Time-based linear interpolation (accounts for irregular gaps).
    # limit_area="inside" means we only fill gaps between valid points,
    # not extrapolate beyond the first/last valid reading.
    for column in ("temperature", "humidity"):
        aggregated[column] = aggregated[column].interpolate(
            method="time", limit_area="inside"
        )
    # Forward-fill categorical columns (device, status) across gaps.
    aggregated[["device", "status"]] = aggregated[["device", "status"]].ffill()
    aggregated["device"] = aggregated["device"].fillna("unknown")
    # Drop any rows still NaN after interpolation (edge gaps).
    aggregated = aggregated.dropna(subset=["temperature", "humidity"])
    aggregated.index.name = "timestamp"
    cleaned = aggregated.reset_index()

    # --- Step 9: Add derived weather metrics ---
    cleaned["dew_point_c"] = dew_point_c(
        cleaned["temperature"].to_numpy(), cleaned["humidity"].to_numpy()
    )
    cleaned["heat_index_c"] = heat_index_c(
        cleaned["temperature"].to_numpy(), cleaned["humidity"].to_numpy()
    )

    report = SanitizationReport(
        input_rows=input_rows,
        output_rows=len(cleaned),
        invalid_timestamp_rows=invalid_timestamps,
        invalid_temperature_values=invalid_temperature_count,
        invalid_humidity_values=invalid_humidity_count,
        impossible_temperature_jumps=impossible_jump_count,
        flatline_rows=flatline_count,
        duplicate_rows=duplicate_rows,
        imputed_gaps=imputed_gaps,
        source_gap_intervals=source_gap_intervals,
        interval=frequency,
    )
    return SanitizationResult(cleaned, report)


# ---------------------------------------------------------------------------
# Window normalization
# ---------------------------------------------------------------------------

def _normalize_window(window: str) -> tuple[str, int, tuple[int, ...]]:
    """Map user-facing window strings to (name, seq_len, lags).

    Accepts many aliases for flexibility (e.g. "1D", "1day", "oneday").
    """
    token = "".join(character for character in window.lower() if character.isalnum())
    if token in {"1d", "1day", "oneday"}:
        return _WINDOWS["1d"]
    if token in {"7d", "7day", "sevenday"}:
        return _WINDOWS["7d"]
    if token in {
        "all", "alldata", "allavailable", "allavailable15d",
        "15d", "15dplus", "30d", "growing30d",
    }:
        return _WINDOWS["all"]
    raise ValueError("window must be '1D', '7D', or 'ALL'.")


# ---------------------------------------------------------------------------
# Model data preparation
# ---------------------------------------------------------------------------

def _model_frame(cleaned: pd.DataFrame, window: str) -> pd.DataFrame:
    """Slice the cleaned frame to the requested window and ensure 5-min cadence.

    Re-resamples to 5 min (defensive: sanitize_telemetry already does this,
    but if the user passed a custom interval, this normalizes it back).
    """
    frame = cleaned.set_index("timestamp").resample(_MODEL_INTERVAL).agg(
        {"temperature": "mean", "humidity": "mean"}
    )
    frame[["temperature", "humidity"]] = frame[
        ["temperature", "humidity"]
    ].interpolate(method="time", limit_area="inside")
    frame = frame.dropna()
    # Slice to the requested lookback window.
    if window == "1D":
        frame = frame.loc[frame.index >= frame.index.max() - pd.Timedelta(days=1)]
    elif window == "7D":
        frame = frame.loc[frame.index >= frame.index.max() - pd.Timedelta(days=7)]
    else:
        frame = frame.loc[frame.index >= frame.index.max() - pd.Timedelta(days=30)]
    return frame


def _feature_frame(frame: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """Build the XGBoost feature matrix.

    Features per target column (temperature, humidity):
      - Lagged values at each specified lag (e.g. 1, 3, 6, 12 steps ago)
      - Rolling means over 3, 6, 12, 24 steps (captures short-term trend)

    Plus cyclical time encodings (sin/cos) so the model can learn
    daily and weekly seasonality without knowing absolute time.
    """
    features = pd.DataFrame(index=frame.index)
    for column in ("temperature", "humidity"):
        for lag in lags:
            features[f"{column}_lag_{lag}"] = frame[column].shift(lag)
        for size in (3, 6, 12, 24):
            features[f"{column}_mean_{size}"] = (
                frame[column].rolling(size, min_periods=size).mean()
            )
    # Cyclical encoding: hour-of-day and day-of-week as sin/cos pairs.
    # This makes 23:00 and 01:00 close in feature space (unlike raw hour).
    hour = frame.index.hour + frame.index.minute / 60.0
    weekday = frame.index.day_of_week
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    features["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    return features


# ---------------------------------------------------------------------------
# Metrics & intervals
# ---------------------------------------------------------------------------

def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """RMSE and MAE — standard regression accuracy metrics."""
    errors = predicted - actual
    return {
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mae": float(np.mean(np.abs(errors))),
    }


def _margin(errors: np.ndarray, minimum: float) -> float:
    """Confidence interval half-width = max(minimum, 90th percentile |error|).

    Using the 90th percentile (not std) makes the interval robust to
    a few large outliers in the validation set.
    """
    finite_errors = np.abs(errors[np.isfinite(errors)])
    if not len(finite_errors):
        return minimum
    return max(minimum, float(np.quantile(finite_errors, 0.9)))


def _feature_description(name: str) -> str:
    """Map a feature column name to a human-readable driver description."""
    if name.startswith("humidity_lag_") or name.startswith("humidity_mean_"):
        return "recent humidity trend"
    if name.startswith("temperature_lag_") or name.startswith("temperature_mean_"):
        return "recent temperature trend"
    if name.startswith("hour_"):
        return "time-of-day pattern"
    if name.startswith("weekday_"):
        return "day-of-week pattern"
    return "recent sensor readings"


def _trend_drivers(frame: pd.DataFrame) -> list[str]:
    """Detect recent 3-hour trends to explain what's driving the forecast.

    Compares the latest reading to the one 36 steps (3 h) ago.
    Returns up to 3 human-readable driver strings.
    """
    drivers: list[str] = []
    current = frame.iloc[-1]
    samples_3h = 36  # 3 hours at 5-min resolution
    if len(frame) > samples_3h:
        earlier = frame.iloc[-1 - samples_3h]
        humidity_change = float(current["humidity"] - earlier["humidity"])
        temperature_change = float(
            current["temperature"] - earlier["temperature"]
        )
        if humidity_change >= 3.0:
            drivers.append("rapid 3h humidity rise")
        elif humidity_change <= -3.0:
            drivers.append("falling 3h humidity")
        if temperature_change <= -1.0:
            drivers.append("recent cooling trend")
        elif temperature_change >= 1.0:
            drivers.append("recent warming trend")
    if not drivers:
        drivers.append("recent temperature and humidity patterns")
    return drivers[:3]


# ---------------------------------------------------------------------------
# XGBoost forecasting
# ---------------------------------------------------------------------------

def _xgboost_forecast(
    frame: pd.DataFrame,
    horizon_steps: int,
    lags: tuple[int, ...],
) -> ModelForecast:
    """Train an XGBoost regressor for each target (temperature, humidity).

    Strategy:
      - Features: lags + rolling means + cyclical time (from _feature_frame).
      - Target: value `horizon_steps` ahead (direct multi-step, not recursive).
      - Split: chronological 80/20 (no shuffling — time series!).
      - Early stopping on the validation split to prevent overfitting.
      - Prediction: use the last row's features (bfill + column-mean fill
        for any NaN from short history).
      - Interval: 90th-percentile validation residual.
      - Drivers: top-2 features by gain importance + trend detection.
    """
    features = _feature_frame(frame, lags)
    # The "future" row: we want to predict the next point, so we use the
    # last row's features. bfill handles any leading NaNs; fillna(mean)
    # is a neutral fallback (avoids injecting a fake 0.0 reading).
    future_features = features.iloc[[-1]].bfill().fillna(features.mean())

    # Build separate datasets for temperature and humidity targets.
    datasets: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
    for target in ("temperature", "humidity"):
        labels = frame[target].shift(-horizon_steps)
        combined = features.copy()
        combined["target"] = labels
        combined = combined.dropna()  # Drop rows where target or features are NaN
        if len(combined) < 30:
            return ModelForecast(
                name="XGBoost",
                available=False,
                reason="Not enough history to train and validate XGBoost.",
            )
        datasets[target] = (combined.drop(columns="target"), combined["target"])

    predictions: dict[str, SensorPrediction] = {}
    metrics: dict[str, dict[str, float]] = {}
    feature_scores: dict[str, float] = {}

    for target, (x_data, y_data) in datasets.items():
        # Chronological split: first 80% train, last 20% validate.
        split = max(1, int(len(x_data) * 0.8))
        if split < 20 or len(x_data) - split < 5:
            return ModelForecast(
                name="XGBoost",
                available=False,
                reason="Not enough held-out samples to report reliable metrics.",
            )

        # 150 trees, depth 4, early stopping at 15 rounds of no improvement.
        # This gives the model enough capacity without overfitting small datasets.
        model = XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            n_jobs=1,
            random_state=7,
            verbosity=0,
            early_stopping_rounds=15,
        )
        model.fit(
            x_data.iloc[:split],
            y_data.iloc[:split],
            eval_set=[(x_data.iloc[split:], y_data.iloc[split:])],
            verbose=False,
        )

        # Validation metrics (from the held-out 20%).
        validation = model.predict(x_data.iloc[split:])
        actual = y_data.iloc[split:].to_numpy(dtype=float)
        metrics[target] = _metrics(actual, validation)
        residuals = actual - validation

        # Point prediction for the next horizon.
        # Clip to physically plausible bounds.
        lower_limit, upper_limit = (-40.0, 85.0) if target == "temperature" else (0.0, 100.0)
        value = float(
            np.clip(model.predict(future_features[x_data.columns])[0], lower_limit, upper_limit)
        )
        margin = _margin(residuals, 0.3 if target == "temperature" else 2.0)
        predictions[target] = SensorPrediction(
            value=value,
            lower=max(lower_limit, value - margin),
            upper=min(upper_limit, value + margin),
        )

        # Accumulate feature importance (gain) across both targets.
        booster_scores = model.get_booster().get_score(importance_type="gain")
        for feature, score in booster_scores.items():
            feature_scores[feature] = feature_scores.get(feature, 0.0) + float(score)

    # Top-2 features by gain → human-readable driver labels.
    top_features = sorted(
        feature_scores.items(), key=lambda item: item[1], reverse=True
    )[:2]
    drivers = list(dict.fromkeys(_feature_description(name) for name, _ in top_features))
    drivers.extend(_trend_drivers(frame))
    return ModelForecast(
        name="XGBoost",
        available=True,
        predictions=predictions,
        metrics=metrics,
        drivers=tuple(list(dict.fromkeys(drivers))[:3]),
    )


# ---------------------------------------------------------------------------
# Recurrent (LSTM/GRU) forecasting
# ---------------------------------------------------------------------------

def _make_recurrent_model(
    recurrent_type: Literal["LSTM", "GRU"], hidden_size: int = 8
) -> torch.nn.Module:
    """Build a single-layer recurrent regressor.

    Architecture: [input_size=2] → LSTM/GRU(hidden=8) → Linear(8→2)
    The recurrent layer processes the full sequence; only the last hidden
    state is used for the output (standard for sequence-to-point regression).
    """
    recurrent_layer = torch.nn.LSTM if recurrent_type == "LSTM" else torch.nn.GRU

    class RecurrentRegressor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.recurrent = recurrent_layer(
                input_size=2, hidden_size=hidden_size, batch_first=True
            )
            self.output = torch.nn.Linear(hidden_size, 2)

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            # values: (batch, seq_len, 2) → output: (batch, 2)
            sequence, _ = self.recurrent(values)
            return self.output(sequence[:, -1, :])

    return RecurrentRegressor()


def _lstm_forecast(
    frame: pd.DataFrame,
    horizon_steps: int,
    sequence_length: int,
    recurrent_type: Literal["LSTM", "GRU"],
) -> ModelForecast:
    """Train a lightweight LSTM/GRU for multi-step forecasting.

    Strategy:
      - Sliding windows of `sequence_length` (temp, humidity) pairs.
      - Target: the value `horizon_steps` after the last element of the window.
      - StandardScaler on inputs and targets (fit on train split only).
      - Train 2 epochs, track best validation loss, restore best checkpoint.
      - No extra "retrain on all data" step → metrics match the deployed model.
      - Single-threaded CPU, guarded by _TORCH_TRAIN_LOCK.
    """
    values = frame[["temperature", "humidity"]].to_numpy(dtype=np.float32)
    sample_count = len(values) - sequence_length - horizon_steps + 1
    if sample_count < 40:
        return ModelForecast(
            name=f"PyTorch {recurrent_type}",
            available=False,
            reason=(
                "Not enough samples for this sequence length and forecast "
                "horizon; collect more history or select a shorter horizon."
            ),
        )

    # Build sliding-window sequences and corresponding targets.
    sequences = np.stack(
        [
            values[index : index + sequence_length]
            for index in range(sample_count)
        ]
    )
    target_indices = (
        np.arange(sample_count) + sequence_length - 1 + horizon_steps
    )
    targets = values[target_indices]

    # Chronological 80/20 split.
    split = max(1, int(sample_count * 0.8))
    if split < 24 or sample_count - split < 8:
        return ModelForecast(
            name=f"PyTorch {recurrent_type}",
            available=False,
            reason="Not enough training and validation sequences yet.",
        )

    # Scale inputs and targets. Fit ONLY on the train split to avoid
    # data leakage from the validation period.
    input_scaler = StandardScaler()
    target_scaler = StandardScaler()
    input_scaler.fit(sequences[:split].reshape(-1, 2))
    target_scaler.fit(targets[:split])
    scaled_sequences = input_scaler.transform(
        sequences.reshape(-1, 2)
    ).reshape(sequences.shape).astype(np.float32)
    scaled_targets = target_scaler.transform(targets).astype(np.float32)

    device = torch.device("cpu")
    # Lock: torch.set_num_threads is process-global; serialize concurrent calls.
    with _TORCH_TRAIN_LOCK:
        old_thread_count = torch.get_num_threads()
        torch.set_num_threads(1)  # Avoid oversubscription on small models.
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)  # Reproducibility.
                model = _make_recurrent_model(recurrent_type).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                loss_function = torch.nn.MSELoss()
                x_train = torch.from_numpy(scaled_sequences[:split]).to(device)
                y_train = torch.from_numpy(scaled_targets[:split]).to(device)
                x_valid = torch.from_numpy(scaled_sequences[split:]).to(device)
                y_valid = torch.from_numpy(scaled_targets[split:]).to(device)

                # Train 2 epochs, tracking the best validation checkpoint.
                # This is intentionally short — the model is tiny (2→8→2)
                # and we want a fast, stable baseline, not a tuned model.
                model.train()
                best_validation_loss = float("inf")
                best_state: dict[str, torch.Tensor] | None = None
                for _ in range(2):
                    for start in range(0, split, 128):
                        batch_x = x_train[start : start + 128]
                        batch_y = y_train[start : start + 128]
                        optimizer.zero_grad(set_to_none=True)
                        loss = loss_function(model(batch_x), batch_y)
                        loss.backward()
                        optimizer.step()

                    # Evaluate on validation split after each epoch.
                    model.eval()
                    with torch.no_grad():
                        validation_loss = float(
                            loss_function(model(x_valid), y_valid).item()
                        )
                    # Save the best checkpoint (simple early-stopping proxy).
                    if validation_loss < best_validation_loss:
                        best_validation_loss = validation_loss
                        best_state = {
                            key: value.detach().clone()
                            for key, value in model.state_dict().items()
                        }
                    model.train()

                if best_state is None:
                    raise RuntimeError("LSTM training did not produce a validation checkpoint.")

                # Restore the best checkpoint so metrics and prediction
                # come from the SAME model (no post-metric retrain).
                model.load_state_dict(best_state)
                model.eval()

                # Compute validation metrics from the best checkpoint.
                with torch.no_grad():
                    validation_scaled = model(x_valid).cpu().numpy()
                validation = target_scaler.inverse_transform(validation_scaled)
                actual = targets[split:]
                validation_errors = actual - validation
                target_metrics = {
                    name: _metrics(actual[:, index], validation[:, index])
                    for index, name in enumerate(("temperature", "humidity"))
                }

                # Predict the next horizon using the last observed window.
                last_sequence = values[-sequence_length:]
                scaled_last = input_scaler.transform(last_sequence).astype(np.float32)
                with torch.no_grad():
                    scaled_prediction = model(
                        torch.from_numpy(scaled_last[None, :, :]).to(device)
                    ).cpu().numpy()
                prediction = target_scaler.inverse_transform(scaled_prediction)[0]
        finally:
            torch.set_num_threads(old_thread_count)  # Restore original thread count.

    # Build predictions with confidence intervals from validation residuals.
    predictions: dict[str, SensorPrediction] = {}
    for index, target in enumerate(("temperature", "humidity")):
        lower_limit, upper_limit = (-40.0, 85.0) if target == "temperature" else (0.0, 100.0)
        minimum_margin = 0.3 if target == "temperature" else 2.0
        margin = _margin(validation_errors[:, index], minimum_margin)
        value = float(np.clip(prediction[index], lower_limit, upper_limit))
        predictions[target] = SensorPrediction(
            value=value,
            lower=max(lower_limit, value - margin),
            upper=min(upper_limit, value + margin),
        )
    return ModelForecast(
        name=f"PyTorch {recurrent_type}",
        available=True,
        predictions=predictions,
        metrics=target_metrics,
        drivers=tuple(_trend_drivers(frame)),
    )


# ---------------------------------------------------------------------------
# Public API: forecast
# ---------------------------------------------------------------------------

def forecast_telemetry(
    data: pd.DataFrame,
    horizon_hours: int = 3,
    window: str = "1D",
    recurrent_type: Literal["LSTM", "GRU"] = "LSTM",
) -> ForecastResult:
    """Train lightweight XGBoost and recurrent forecasts from cleaned telemetry.

    Args:
        data: Raw sensor DataFrame (any column aliases accepted).
        horizon_hours: Forecast ahead 1–6 hours (integer).
        window: Lookback window — "1D", "7D", or "ALL" (30 days).
        recurrent_type: "LSTM" or "GRU".

    Returns:
        ForecastResult with both model outputs, sanitization report, and warnings.
    """
    # --- Validate horizon_hours ---
    # Reject bools (True/1 would pass an int check otherwise).
    if isinstance(horizon_hours, bool):
        raise ValueError("horizon_hours must be an integer between 1 and 6.")
    # Accept float inputs (e.g. from JSON) but require an integral value.
    try:
        numeric_horizon = float(horizon_hours)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("horizon_hours must be an integer between 1 and 6.") from exc
    if (
        not math.isfinite(numeric_horizon)
        or not numeric_horizon.is_integer()
        or not 1 <= numeric_horizon <= 6
    ):
        raise ValueError("horizon_hours must be between 1 and 6.")
    horizon_hours = int(numeric_horizon)

    if recurrent_type not in ("LSTM", "GRU"):
        raise ValueError("recurrent_type must be 'LSTM' or 'GRU'.")

    # --- Sanitize and slice ---
    normalized_window, sequence_length, lags = _normalize_window(window)
    sanitized = sanitize_telemetry(data, interval=_MODEL_INTERVAL)
    frame = _model_frame(sanitized.frame, normalized_window)
    horizon_steps = horizon_hours * 12  # hours → 5-min steps
    warnings: list[str] = []

    # --- Early exit if not enough history ---
    # 48 points × 5 min = 4 hours minimum.
    if len(frame) < 48:
        reason = "At least 4 hours of 5-minute readings are needed to forecast."
        unavailable = {
            "xgboost": ModelForecast("XGBoost", False, reason=reason),
            recurrent_type.lower(): ModelForecast(
                f"PyTorch {recurrent_type}", False, reason=reason
            ),
        }
        return ForecastResult(
            horizon_hours=horizon_hours,
            window=normalized_window,
            interval=_MODEL_INTERVAL,
            history_points=len(frame),
            sanitization=sanitized.report,
            models=unavailable,
            warnings=(reason,),
        )

    # --- Train both models ---
    xgb_result = _xgboost_forecast(frame, horizon_steps, lags)
    recurrent_result = _lstm_forecast(
        frame, horizon_steps, sequence_length, recurrent_type
    )
    for result in (xgb_result, recurrent_result):
        if not result.available and result.reason:
            warnings.append(f"{result.name}: {result.reason}")

    return ForecastResult(
        horizon_hours=horizon_hours,
        window=normalized_window,
        interval=_MODEL_INTERVAL,
        history_points=len(frame),
        sanitization=sanitized.report,
        models={
            "xgboost": xgb_result,
            recurrent_type.lower(): recurrent_result,
        },
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Public API: advisory text
# ---------------------------------------------------------------------------
def generate_advisory(
    result: ForecastResult,
    language: Literal["English", "Hinglish"] = "English",
    humidity_threshold_pct: float = 85.0,
    temperature_threshold_c: float = 32.0,
) -> str:
    if not 0.0 <= humidity_threshold_pct <= 100.0:
        raise ValueError("humidity_threshold_pct must be between 0 and 100.")
    if language not in ("English", "Hinglish"):
        raise ValueError("language must be 'English' or 'Hinglish'.")

    available = [m for m in result.models.values() if m.available]
    if not available:
        return (
            "Forecast unavailable; collect more valid readings."
            if language == "English"
            else "Forecast abhi available nahi hai; aur valid readings collect karein."
        )

    humidity_upper = float(np.median([
        m.predictions["humidity"].upper
        for m in available
        if "humidity" in m.predictions
    ]) )
    temperature_upper = float(np.median([
        m.predictions["temperature"].upper
        for m in available
        if "temperature" in m.predictions
    ]) )
    humidity_value = float(np.median([
        m.predictions["humidity"].value
        for m in available
        if "humidity" in m.predictions
    ]) )
    temperature_value = float(np.median([
        m.predictions["temperature"].value
        for m in available
        if "temperature" in m.predictions
    ]) )

    h = result.horizon_hours
    risks: list[str] = []

    if humidity_upper >= humidity_threshold_pct:
        risks.append(
            f"Humidity may reach {humidity_upper:.0f}% (now {humidity_value:.0f}%) "
            f"within {h} h — threshold {humidity_threshold_pct:.0f}% breached. "
            "Check storage ventilation."
            if language == "English"
            else f"Namli {humidity_upper:.0f}% tak ja sakti hai (ab {humidity_value:.0f}%) "
                 f"aagla {h} ghante mein — limit {humidity_threshold_pct:.0f}% cross. "
                 "Ventilation check karein."
        )
    if temperature_upper >= temperature_threshold_c:
        risks.append(
            f"Temperature may reach {temperature_upper:.1f}°C (now {temperature_value:.1f}°C) "
            f"within {h} h — threshold {temperature_threshold_c:.1f}°C breached. "
            "Check ventilation and sensor placement."
            if language == "English"
            else f"Temperature {temperature_upper:.1f}°C tak ja sakta hai "
                 f"(ab {temperature_value:.1f}°C) aagla {h} ghante mein — "
                 f"limit {temperature_threshold_c:.1f}°C cross. "
                 "Ventilation aur sensor placement check karein."
        )
    if not risks:
        risks.append(
            f"No threshold breach predicted (T≈{temperature_value:.1f}°C, "
            f"RH≈{humidity_value:.0f}%). Continue monitoring."
            if language == "English"
            else f"Koi threshold breach nahi (T≈{temperature_value:.1f}°C, "
                 f"RH≈{humidity_value:.0f}%). Monitoring jaari rakhein."
        )
    return " ".join(risks)   