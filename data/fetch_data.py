"""
Automated Dataset Fetch Script for Credit Card Fraud Detection Dataset.
Downloads creditcard_31_columns.csv directly into data/ if not already present.
"""

import os
import re
import requests
from bs4 import BeautifulSoup

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(DATA_DIR, "creditcard_31_columns.csv")
FILE_ID = "1gWf0jBH32jExHimIVbCkAePl4uAKMY--"


def fetch_dataset(out_path: str = DEFAULT_OUT):
    if os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Dataset already exists at {out_path} ({size_mb:.2f} MB).")
        return out_path

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    session = requests.Session()
    url = f"https://drive.google.com/uc?export=download&id={FILE_ID}"
    r = session.get(url)
    soup = BeautifulSoup(r.text, "html.parser")
    form = soup.find("form", id="download-form")

    if form:
        action = form.get("action")
        inputs = {inp.get("name"): inp.get("value") for inp in form.find_all("input") if inp.get("name")}
        res = session.get(action, params=inputs, stream=True)
    else:
        res = session.get(url, stream=True)

    total_bytes = 0
    with open(out_path, "wb") as f:
        for chunk in res.iter_content(chunk_size=4 * 1024 * 1024):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

    print(f"Download completed: {out_path} ({total_bytes / (1024 * 1024):.2f} MB)")
    return out_path


if __name__ == "__main__":
    fetch_dataset()
