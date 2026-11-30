
import json
import pandas as pd
from pathlib import Path


# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Convert Firebase JSON into CSV
def convert_json_to_csv(phase_folder, json_filename):

    # Define input and output folders
    folder_json = PROJECT_ROOT / "datasets" / phase_folder / "raw"
    folder_csv = PROJECT_ROOT / "datasets" / phase_folder / "processed"

    # Define file paths
    json_path = folder_json / json_filename
    csv_path = folder_csv / "DHT22_Dataset.csv"

    # Check whether input file exists
    if not json_path.exists():
        print(f"JSON file not found: {json_path}")
        return

    # Create processed folder if it doesn't exist
    folder_csv.mkdir(parents=True, exist_ok=True)

    # Read JSON file
    with open(json_path, "r", encoding="utf-8") as file:
        firebase_data = json.load(file)

    # Extract history records
    history = firebase_data["02_history"]

    # Convert JSON into DataFrame
    data = pd.DataFrame([
        {
            "record_id": record_id,
            "humidity": values.get("humidity"),
            "status": values.get("status"),
            "temperature": values.get("temperature"),
            "timestamp": values.get("timestamp")
        }
        for record_id, values in history.items()
    ])

    # Sort records by timestamp
    data = data.sort_values(
        "timestamp",
        key=lambda col: pd.to_numeric(col, errors="coerce")
    ).reset_index(drop=True)

    # Save CSV file
    data.to_csv(csv_path, index=False)

    print("\nConversion completed!")
    print(f"Input  : {json_path}")
    print(f"Output : {csv_path}")
    print(f"Records: {len(data)}")


# Phase 1: 1-Day Dataset
convert_json_to_csv(
    "phase_1_1day",
    "1day_dataFirebase.json"
)

# Phase 2: 7-Day Dataset
convert_json_to_csv(
    "phase_2_7day",
    "7day_dataFirebase.json"
)
