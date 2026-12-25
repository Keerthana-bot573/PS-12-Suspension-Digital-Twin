"""Download a real public in-vehicle sensor dataset from Zenodo.
Dataset: In-vehicle Sensing Datasets (GPS, 6DOF IMU and OBD), DOI 10.5281/zenodo.10044775.
The archive is ~82 MB. Internet access is required.
"""
from pathlib import Path
import requests, zipfile, io, sys

RECORD_ID = "10044775"
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def main():
    api = f"https://zenodo.org/api/records/{RECORD_ID}"
    print("Reading Zenodo record metadata...")
    r = requests.get(api, timeout=60)
    r.raise_for_status()
    record = r.json()
    files = record.get("files", [])
    if not files:
        raise RuntimeError("No downloadable files found in Zenodo record.")
    # Download the main archive if present, otherwise the largest file.
    candidates = sorted(files, key=lambda x: x.get("size", 0), reverse=True)
    chosen = next((f for f in candidates if f["key"].lower().endswith(".zip")), candidates[0])
    url = chosen["links"]["self"]
    target = OUT / chosen["key"]
    if not target.exists():
        print(f"Downloading {chosen['key']} ({chosen.get('size', 0)/1e6:.1f} MB)...")
        with requests.get(url, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(target, "wb") as out:
                for chunk in resp.iter_content(1024 * 1024):
                    if chunk:
                        out.write(chunk)
    else:
        print("Archive already exists:", target)
    if target.suffix.lower() == ".zip":
        print("Extracting archive...")
        with zipfile.ZipFile(target) as zf:
            zf.extractall(OUT / "extracted")
        print("Extracted to", OUT / "extracted")
    else:
        print("Downloaded file:", target)
    print("\\nNext: run streamlit run app.py and upload a CSV/JSONL sensor file from the extracted dataset.")
    print("The Zenodo dataset stores IMU, GPS and OBD streams in separate files; the app synchronizes them by timestamp.")

if __name__ == "__main__":
    main()
