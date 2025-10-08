import argparse
import json
import os
import sys
import numpy as np
from PIL import Image

# --- Add models folder to sys.path ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.append(MODELS_DIR)

# --- Import Fishial classifier ---
from fish_classification.inference import EmbeddingClassifier


def main():
    parser = argparse.ArgumentParser(description="Classify a fish image using the Fishial model.")
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument(
        "--model_dir",
        default=os.path.join(MODELS_DIR, "fish_classification"),
        help="Path to the fish classification model directory.",
    )
    args = parser.parse_args()

    dataset_path = os.path.join(args.model_dir, "database.pt")
    model_path = os.path.join(args.model_dir, "model.ckpt")
    labels_path = os.path.join(args.model_dir, "labels.json")

    # --- Sanity checks ---
    for path in [dataset_path, model_path, labels_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ Missing required file: {path}")
    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"❌ Image not found: {args.image_path}")

    # --- Load class labels (key = name, value = index) ---
    with open(labels_path, "r") as f:
        labels_raw = json.load(f)

    # Convert {name: index} → list where index i = name
    labels = [None] * (max(labels_raw.values()) + 1)
    for name, idx in labels_raw.items():
        labels[idx] = name

    # --- Build configuration for EmbeddingClassifier ---
    config = {
        "dataset": {"path": dataset_path},
        "model": {"path": model_path, "device": "cpu"},
        "log_level": "INFO",
    }

    print("🔹 Loading fish classification model...")
    classifier = EmbeddingClassifier(config)

    # --- Load and prepare image ---
    image = Image.open(args.image_path).convert("RGB")
    img_np = np.array(image)

    print("🔹 Running inference...")
    results = classifier(img_np)

    # Normalize output
    if not results:
        print("⚠️ No fish detected or prediction too uncertain.")
        return

    # Some versions return [PredictionResult], others [[PredictionResult, ...]]
    first_item = results[0]
    if isinstance(first_item, list):
        top_result = max(first_item, key=lambda r: r.accuracy)
    else:
        top_result = first_item

    print("\n✅ Predicted Fish:")
    print(f"Name: {top_result.name}")
    print(f"Species ID: {top_result.species_id}")
    print(f"Accuracy: {top_result.accuracy:.4f}")
    print(f"Distance: {top_result.distance:.4f}\n")

    # --- Optional: Save results to CSV log ---
    os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
    log_path = os.path.join(BASE_DIR, "results", "classifications.csv")

    with open(log_path, "a") as f:
        f.write(f"{os.path.basename(args.image_path)},{top_result.name},{top_result.species_id},{top_result.accuracy:.4f},{top_result.distance:.4f}\n")

    print(f"📄 Saved result to {log_path}")


if __name__ == "__main__":
    main()