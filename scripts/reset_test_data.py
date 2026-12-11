#!/usr/bin/env python3
"""Reset local test data and optional Supabase telemetry/forecast tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.database import get_config, get_supabase_client


def reset_local() -> None:
    config = get_config()
    path = Path(config.rolling_data_path)
    if path.exists():
        path.unlink()
        print(f"Removed local rolling CSV: {path}")
    else:
        print(f"Local rolling CSV already absent: {path}")


def reset_supabase() -> None:
    client = get_supabase_client()
    if client is None:
        raise SystemExit("Supabase reset unavailable: check SUPABASE_URL and SUPABASE_KEY.")

    for table in ("forecast_points", "forecast_runs", "accuracy_benchmarks", "alert_logs", "telemetry_readings"):
        client.table(table).delete().neq("created_at", "1900-01-01T00:00:00Z").execute()
    print("Reset Supabase telemetry, forecasts, benchmarks, and alert logs.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__name__)
    parser.add_argument("--confirm", action="store_true", required=True)
    parser.add_argument("--supabase", action="store_true")
    args = parser.parse_args()

    reset_local()
    if args.supabase:
        reset_supabase()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
