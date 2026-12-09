"""
Download the Cleveland Heart Disease dataset from UCI repository.
"""

import os
import urllib.request

URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/heart.csv",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/cleveland-heart-disease.csv"
]

OUTPUT_PATH = "data/raw/processed.cleveland.data"

def download():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    if os.path.exists(OUTPUT_PATH) and os.path.getsize(OUTPUT_PATH) > 1000:
        print(f"File already exists: {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH)} bytes)")
        return

    success = False
    for url in URLS:
        try:
            print(f"Trying download from {url}...")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as response, open(OUTPUT_PATH, "wb") as out_file:
                out_file.write(response.read())
            
            with open(OUTPUT_PATH, "r") as f:
                lines = [line.strip() for line in f if line.strip()]
            print(f"Downloaded {len(lines)} lines to {OUTPUT_PATH}")
            if len(lines) >= 300:
                success = True
                break
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            if os.path.exists(OUTPUT_PATH):
                os.remove(OUTPUT_PATH)

    if not success:
        raise RuntimeError("Failed to download Cleveland Heart Disease dataset from all sources.")

if __name__ == "__main__":
    download()

