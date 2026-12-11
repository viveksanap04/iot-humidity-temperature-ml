#!/usr/bin/env python3
"""Collect Firebase telemetry and update the local/Supabase data stores."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from src.database import (
    get_config,
    has_firebase_config,
    read_rolling_csv,
    sync_sources,
)


def _read_via_service_account(config: Any) -> tuple[Any, Any]:
    try:
        import firebase_admin
        from firebase_admin import credentials, db
    except ImportError as exc:
        raise RuntimeError("firebase-admin is not installed.") from exc

    service_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    service_path = config.firebase_service_account_path
    if service_json:
        credential = credentials.Certificate(json.loads(service_json))
    elif service_path:
        credential = credentials.Certificate(service_path)
    else:
        raise RuntimeError("No Firebase service account credential is configured.")

    if not firebase_admin._apps:
        firebase_admin.initialize_app(
            credential,
            {"databaseURL": config.firebase_database_url},
        )
    live = db.reference(config.live_path).get()
    history = db.reference(config.history_path).get()
    return live, history


def collect() -> int:
    config = get_config()
    live_payload = None
    history_payload = None
    source = "firebase"

    if has_firebase_config(config):
        try:
            live_payload, history_payload = _read_via_service_account(config)
        except (RuntimeError, ValueError, json.JSONDecodeError):
            live_payload = None
            history_payload = None

    if live_payload is None and history_payload is None:
        from src.database import fetch_firebase_node

        try:
            live_payload = fetch_firebase_node(config, config.live_path)
            history_payload = fetch_firebase_node(config, config.history_path)
        except (RuntimeError, ValueError, json.JSONDecodeError):
            source = "offline"
            live_payload = None
            history_payload = None

    result = sync_sources(
        config=config,
        live_payload=live_payload,
        history_payload=history_payload,
    )
    source = result.source

    print(
        json.dumps(
            {
                "source": source,
                "rolling_rows": result.rolling_rows,
                "new_history_rows": result.new_history_rows,
                "supabase_rows_synced": result.supabase_rows_synced,
                "warnings": list(result.warnings),
            },
            indent=2,
        )
    )
    return 0


def verify() -> int:
    frame = read_rolling_csv()
    if frame.empty:
        raise SystemExit("Verification failed: rolling telemetry CSV is empty.")
    print(
        json.dumps(
            {
                "verified": True,
                "rolling_rows": len(frame),
                "latest_timestamp": str(frame["timestamp"].max()),
                "path": str(get_config().rolling_data_path),
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__name__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that the rolling telemetry CSV contains data.",
    )
    args = parser.parse_args()

    collect()
    if args.verify:
        return verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
