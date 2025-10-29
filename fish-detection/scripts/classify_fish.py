# scripts/classify_fish.py
import numpy as np
from PIL import Image

# Global classifier cache so we load the model only once
_classifier = None

def _get_classifier():
    """
    Lazy-loads and caches the EmbeddingClassifier from your model package.
    """
    global _classifier
    if _classifier is None:
        from models.fish_classification.inference import EmbeddingClassifier
        config = {
            "dataset": {"path": "models/fish_classification/database.pt"},
            "model": {"path": "models/fish_classification/model.ckpt", "device": "cpu"}
        }
        _classifier = EmbeddingClassifier(config)
    return _classifier

def classify_image(image_path: str):
    """
    Runs the fish classification model on a single image.
    Returns (scientific_name, danger_status).
    """
    classifier = _get_classifier()
    img = np.array(Image.open(image_path).convert("RGB"))
    results = classifier(img)

    if not results:
        return "Unknown", "Unknown"

    preds = results[0] if isinstance(results[0], list) else results
    # Choose the best by accuracy if available; else fall back gracefully
    top = max(preds, key=lambda r: getattr(r, "accuracy", 0.0))

    name = getattr(top, "name", "Unknown")
    # Simple danger heuristic (you also have your metadata script for better tags)
    danger = "Yes" if any(k in name.lower() for k in ["shark", "barracuda", "moray", "stingray"]) else "No"
    return name, danger
