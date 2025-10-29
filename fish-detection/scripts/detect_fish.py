# scripts/detect_fish.py
import os
import cv2
import importlib.util
from typing import List

def load_detector(model_dir="models/fish_detector_boundingbox"):
    """
    Loads the YOLOInference detector from Fishial's bounding-box model (TorchScript).
    Returns (detector_instance, imported_module).
    """
    inference_path = os.path.join(model_dir, "inference.py")
    model_path = os.path.join(model_dir, "model.ts")

    if not os.path.exists(inference_path):
        raise FileNotFoundError(f"inference.py not found at {inference_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model.ts not found at {model_path}")

    # Dynamically import inference.py
    spec = importlib.util.spec_from_file_location("fish_detector_inference", inference_path)
    fish_infer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fish_infer)

    # Instantiate YOLOInference explicitly (v8 output shape worked best)
    if hasattr(fish_infer, "YOLOInference"):
        detector = fish_infer.YOLOInference(
            model_path=model_path,
            yolo_ver='v8',
            conf_threshold=0.25,
            nms_threshold=0.45
        )
    else:
        raise RuntimeError("YOLOInference class not found in inference.py")

    return detector, fish_infer

def detect_and_crop(detector, image_path: str, output_dir="temp_crops") -> List[str]:
    """
    Runs YOLOInference.predict() and crops detected fish into separate images.
    Returns list of crop file paths.
    """
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    preds = detector.predict(img_bgr)  # list per image; we passed one image
    if not preds or len(preds[0]) == 0:
        print("No fish detected.")
        return []

    detections = preds[0]  # list[YOLOResult]
    crop_paths = []

    for i, result in enumerate(detections, start=1):
        x1, y1, x2, y2 = result.get_box()
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop_path = os.path.join(output_dir, f"fish_{i}.jpg")
        cv2.imwrite(crop_path, crop)
        crop_paths.append(crop_path)
        print(f"Saved crop: {crop_path} (score={result.get_score():.2f})")

    return crop_paths
