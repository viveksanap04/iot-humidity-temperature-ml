# IoT Humidity and Temperature ML

A Streamlit dashboard for ESP32/DHT22 telemetry, rolling CSV storage, Supabase persistence, and XGBoost/LSTM/GRU forecasts.

## Prerequisites

- Python 3.10 or newer
- A Firebase Realtime Database project (optional for demo/offline mode)
- A Supabase project (optional)

## Clone and install

```powershell
git clone https://github.com/viveksanap04/iot-humidity-temperature-ml.git
cd iot-humidity-temperature-ml
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
git clone https://github.com/viveksanap04/iot-humidity-temperature-ml.git
cd iot-humidity-temperature-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment variables

Copy [.env.example](.env.example) to `.env` for local development:

```powershell
Copy-Item .env.example .env
```

| Variable | Required | Purpose |
|---|---:|---|
| `FIREBASE_DATABASE_URL` | No | Firebase Realtime Database HTTPS URL, for example `https://PROJECT-ID-default-rtdb.firebaseio.com` |
| `FIREBASE_DATABASE_ID_TOKEN` | No | Firebase ID token for REST reads/writes |
| `FIREBASE_SERVICE_ACCOUNT_PATH` | No | Path to a local service-account JSON file |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | No | Inline service-account JSON for GitHub Actions or Streamlit Cloud |
| `FIREBASE_LIVE_PATH` | No | Live payload path; defaults to `01_live_sensor` |
| `FIREBASE_HISTORY_PATH` | No | History payload path; defaults to `02_history` |
| `FIREBASE_PREDICTIONS_PATH` | No | Prediction write-back path; defaults to `03_predictions` |
| `SUPABASE_URL` | No | Supabase project URL |
| `SUPABASE_KEY` | No | Server-side Supabase key. Keep it secret and never expose it in browser code |
| `ROLLING_DATA_PATH` | No | Local rolling CSV path; defaults to `data/rolling_telemetry.csv` |
| `DEMO_MODE` | No | `true` enables generated demo telemetry when Firebase is unavailable; defaults to `true` |
| `DATABASE_TIMEOUT_SECONDS` | No | Firebase/HTTP timeout in seconds; defaults to `8` |

For Streamlit Cloud, add the same values under **Advanced settings > Secrets** using a TOML mapping, for example:

```toml
FIREBASE_DATABASE_URL = "https://PROJECT-ID-default-rtdb.firebaseio.com"
FIREBASE_DATABASE_ID_TOKEN = ""
SUPABASE_URL = "https://PROJECT-ID.supabase.co"
SUPABASE_KEY = "your-server-only-key"
ROLLING_DATA_PATH = "data/rolling_telemetry.csv"
DEMO_MODE = "true"
DATABASE_TIMEOUT_SECONDS = "8"
```

Never commit `.env`, `.streamlit/secrets.toml`, or a service-account JSON file.

## Firebase setup

1. Create a Firebase project and a Realtime Database.
2. Copy the database URL into `FIREBASE_DATABASE_URL`.
3. For REST reads with rules that require authentication, create a Firebase ID token and set `FIREBASE_DATABASE_ID_TOKEN`.
4. For scheduled server collection, create a service account with Firebase Realtime Database access, download its JSON, and set either:
   - local: `FIREBASE_SERVICE_ACCOUNT_PATH=service-account.json`, or
   - GitHub Actions/Cloud: `FIREBASE_SERVICE_ACCOUNT_JSON` to the complete JSON content.
5. Apply [firebase-rules.json](firebase-rules.json) to Realtime Database rules.

The dashboard must not use a service-account key. Local development and Streamlit Cloud may use the REST URL plus an ID token or demo mode.

## Supabase setup

1. Create a Supabase project.
2. Run [schema.sql](schema.sql) in the Supabase SQL Editor.
3. The SQL enables RLS and creates least-privilege policies.
4. Set `SUPABASE_URL` and `SUPABASE_KEY`.
5. Use a server-only service-role key for collection/forecast writes. Do not place this key in browser code or public repositories.

The dashboard uses the service key only from its server process. In production, prefer a dedicated backend or Edge Function if public users gain direct access.

## Run locally

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

The app will:

1. read `ROLLING_DATA_PATH`,
2. bootstrap from the phase-1 Firebase export if the rolling CSV is empty,
3. attempt live sync or generate demo telemetry according to `DEMO_MODE`,
4. sanitize telemetry and train the selected forecast models.

## Collect data

Run collection once locally:

```powershell
python collect.py
```

Verify the expected data and storage state:

```powershell
python collect.py --verify
```

The collector first uses a configured Firebase service account, then falls back to REST with `FIREBASE_DATABASE_ID_TOKEN`, and finally uses the configured demo/offline policy.

## Run tests

```powershell
python -m pytest -q
python scripts/reset_test_data.py --confirm
python collect.py --verify
```

## Reset test data

Reset only the local rolling CSV:

```powershell
python scripts/reset_test_data.py --confirm
```

To reset Supabase records as well, set `SUPABASE_URL` and `SUPABASE_KEY` and run:

```powershell
python scripts/reset_test_data.py --confirm --supabase
```

The reset script never deletes raw Firebase JSON datasets or the `.env` file.

## Scheduled collection

The GitHub Actions workflow in [.github/workflows/collect.yml](.github/workflows/collect.yml) runs every 30 minutes. Configure these repository secrets:

- `FIREBASE_DATABASE_URL`
- `FIREBASE_DATABASE_ID_TOKEN` or `FIREBASE_SERVICE_ACCOUNT_JSON`
- `SUPABASE_URL`
- `SUPABASE_KEY`
- `ROLLING_DATA_PATH` is optional and may be a repository variable

The workflow verifies the rolling CSV after collection.

## Deploy to Streamlit Cloud

1. Push the repository to GitHub.
2. Create a Streamlit Cloud app.
3. Set the entrypoint to `app.py`.
4. Choose Python 3.10 or newer.
5. Add Streamlit secrets using the TOML example above.
6. Deploy and open the app URL.
7. Confirm:
   - the app opens with no traceback,
   - “Sync live data” displays new or demo data,
   - the forecast section shows a model result or a clear cold-start warning,
   - CSV download works,
   - Supabase writes appear as forecast runs if configured.
