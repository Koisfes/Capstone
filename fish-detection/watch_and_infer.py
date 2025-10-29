# watch_and_infer.py
import os
import time
import csv
import traceback
from datetime import datetime
import json
from typing import List, Tuple

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")

from tabulate import tabulate

# Your detector & classifier
from scripts.detect_fish import load_detector, detect_and_crop
from scripts.classify_fish import classify_image

# ---------------- Configuration ----------------
WATCH_DIR     = "inbox"        # drop images here
PROCESSED_DIR = "processed"    # images moved here after success
FAILED_DIR    = "failed"       # images moved here on error
CROPS_ROOT    = "temp_crops"   # per-image crops stored here
OUTPUT_DIR    = "output"       # CSV outputs live here

# polling
POLL_SEC      = 2.0
VALID_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
# ------------------------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def stable_file_ready(path: str, wait_sec: float = 0.5, tries: int = 6) -> bool:
    """Ensure the file finished copying: size stable across checks."""
    last_size = -1
    for _ in range(tries):
        if not os.path.exists(path):
            return False
        size = os.path.getsize(path)
        if size > 0 and size == last_size:
            return True
        last_size = size
        time.sleep(wait_sec)
    return False

def write_current_csv(rows: List[List[str]]):
    ensure_dir(OUTPUT_DIR)
    current_csv = os.path.join(OUTPUT_DIR, "current_classification.csv")
    headers = ["Timestamp", "SourceImage", "CropFile", "ScientificName", "Dangerous"]
    with open(current_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

def append_all_csv(rows: List[List[str]]):
    ensure_dir(OUTPUT_DIR)
    all_csv = os.path.join(OUTPUT_DIR, "classification.csv")
    headers = ["Timestamp", "SourceImage", "CropFile", "ScientificName", "Dangerous"]
    new_file = not os.path.exists(all_csv)
    with open(all_csv, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(headers)
        w.writerows(rows)

def print_summary(rows: List[List[str]]):
    """
    Pretty-prints a summary table of detected fish.
    rows = [Timestamp, SourceImage, CropFile, ScientificName, CommonName, Dangerous]
    """
    if not rows:
        print("\n⚠️  No detections to display.")
        return

    table = [
        [
            os.path.basename(r[1]),  # Image
            os.path.basename(r[2]),  # Crop
            r[3],                    # Scientific Name
            r[4],                    # Common Name
            r[5]                     # Dangerous
        ]
        for r in rows
    ]

    print("\n=== 🐠 Classification Summary (latest image) ===")
    print(
        tabulate(
            table,
            headers=["Image", "Crop", "Scientific Name", "Common Name", "Dangerous"],
            tablefmt="fancy_grid"
        )
    )

def process_one_image(detector, image_path: str) -> Tuple[List[List[str]], int]:
    """
    Detects & classifies all fish in the image.
    Returns (csv_rows, num_detected).
    csv_rows rows = [Timestamp, SourceImage, CropFile, ScientificName, CommonName, Dangerous]
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stem = os.path.splitext(os.path.basename(image_path))[0]
    per_image_crops_dir = os.path.join(CROPS_ROOT, f"{stem}_{int(time.time())}")
    ensure_dir(per_image_crops_dir)

    # Load metadata once
    with open("data/fish_metadata.json", "r") as f:
        fish_metadata = json.load(f)

    # Detect and crop (store crops under per-image directory)
    crop_paths = detect_and_crop(detector, image_path, output_dir=per_image_crops_dir)
    rows = []

    for crop in crop_paths:
        species, _ = classify_image(crop)
        meta = fish_metadata.get(species, {
            "scientific_name": species,
            "common_name": "Unknown",
            "dangerous": "Unknown"
        })
        common_name = meta.get("common_name", "Unknown")
        dangerous = meta.get("dangerous", "Unknown")
        rows.append([ts, image_path, crop, species, common_name, dangerous])

    return rows, len(crop_paths)

def main():
    print("Starting folder watcher...")
    ensure_dir(WATCH_DIR)
    ensure_dir(PROCESSED_DIR)
    ensure_dir(FAILED_DIR)
    ensure_dir(CROPS_ROOT)
    ensure_dir(OUTPUT_DIR)

    print("Loading models once (detector + classifier will be reused)...")
    # NOTE: your load_detector returns (detector, fish_infer). Unpack accordingly.
    detector, _ = load_detector()
    print("Models ready.\n")
    print(f"Drop images into: {os.path.abspath(WATCH_DIR)}")
    print("Press Ctrl+C to stop.\n")

    seen = set()

    try:
        while True:
            # scan the inbox
            for name in sorted(os.listdir(WATCH_DIR)):
                src = os.path.join(WATCH_DIR, name)
                if not os.path.isfile(src):
                    continue
                #if name in seen:
                #    continue

                ext = os.path.splitext(name)[1].lower()
                if ext not in VALID_EXTS:
                    continue

                # ensure the file finished copying
                if not stable_file_ready(src):
                    continue

                # mark seen early to avoid duplicate work
                seen.add(name)

                print(f"[NEW] {name}")
                try:
                    rows, n = process_one_image(detector, src)
                    # write CSVs
                    write_current_csv(rows)
                    append_all_csv(rows)
                    print_summary(rows)
                    # move source into processed
                    dst = os.path.join(PROCESSED_DIR, name)
                    os.replace(src, dst)
                    print(f"[OK] {name}: {n} fish → moved to {dst}\n")
                except Exception as e:
                    print(f"[ERR] {name}: {e}")
                    traceback.print_exc()
                    # move source into failed
                    dst = os.path.join(FAILED_DIR, name)
                    try:
                        os.replace(src, dst)
                        print(f"[MOVED] {name} → {dst}\n")
                    except Exception:
                        print("[WARN] Could not move failed file.\n")

            time.sleep(POLL_SEC)
    except KeyboardInterrupt:
        print("\nShutting down watcher. Goodbye.")

if __name__ == "__main__":
    main()
