"""Download and extract Cricsheet IPL data."""
import os
import time
import zipfile
import requests
import config


def download_cricsheet(force=False):
    """Download IPL CSV zip from Cricsheet. Skips if less than 24h old."""
    if not force and os.path.exists(config.CRICSHEET_ZIP):
        age_hours = (time.time() - os.path.getmtime(config.CRICSHEET_ZIP)) / 3600
        if age_hours < 24:
            print(f"Cricsheet zip is {age_hours:.1f}h old, skipping download.")
            return False

    print("Downloading Cricsheet IPL data...")
    resp = requests.get(config.CRICSHEET_URL, timeout=120)
    resp.raise_for_status()
    with open(config.CRICSHEET_ZIP, "wb") as f:
        f.write(resp.content)
    print(f"Downloaded {len(resp.content) / 1024 / 1024:.1f} MB")
    return True


def extract_cricsheet():
    """Extract the zip into data/raw/."""
    print("Extracting...")
    with zipfile.ZipFile(config.CRICSHEET_ZIP, "r") as z:
        z.extractall(config.DATA_RAW)
    csv_count = len([f for f in os.listdir(config.DATA_RAW) if f.endswith(".csv")])
    print(f"Extracted {csv_count} CSV files to {config.DATA_RAW}")


if __name__ == "__main__":
    downloaded = download_cricsheet()
    if downloaded or not os.path.exists(os.path.join(config.DATA_PROCESSED, "matches.parquet")):
        extract_cricsheet()
    else:
        print("Data already extracted and up to date.")
