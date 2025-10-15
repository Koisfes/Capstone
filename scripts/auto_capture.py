import cv2
import os
import time
from datetime import datetime
import subprocess
import numpy as np

INBOX_DIR = os.path.join(os.getcwd(), "inbox")
os.makedirs(INBOX_DIR, exist_ok=True)

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Mild, natural-looking preprocessing to stabilize lighting and color
    for real-world fish detection (preserves natural appearance).
    """

    # --- Step 1: Convert to float for precision
    img = frame.astype(np.float32) / 255.0

    # --- Step 2: Gentle white balance using Gray World assumption
    mean_b = np.mean(img[:, :, 0])
    mean_g = np.mean(img[:, :, 1])
    mean_r = np.mean(img[:, :, 2])
    mean_gray = (mean_r + mean_g + mean_b) / 3.0

    scale_b = mean_gray / (mean_b + 1e-8)
    scale_g = mean_gray / (mean_g + 1e-8)
    scale_r = mean_gray / (mean_r + 1e-8)

    img[:, :, 0] *= scale_b
    img[:, :, 1] *= scale_g
    img[:, :, 2] *= scale_r
    img = np.clip(img, 0, 1)

    # --- Step 3: Mild gamma correction (only a little lift to shadows)
    gamma = 1.1
    img = np.power(img, 1.0 / gamma)

    # --- Step 4: Light dehazing (based on dark channel prior)
    dark_channel = np.min(img, axis=2)
    haze_strength = np.mean(dark_channel)
    if haze_strength > 0.3:  # only apply when the image is clearly hazy
        t = np.clip(1.0 - 0.95 * dark_channel, 0.2, 1.0)
        img = np.clip(img / t[:, :, None], 0, 1)

    # --- Step 5: Slight smoothing to reduce sensor noise
    img = cv2.bilateralFilter((img * 255).astype(np.uint8), 5, 50, 50)
    img = img.astype(np.float32) / 255.0

    # --- Step 6: Re-normalize intensity range gently
    minv, maxv = np.percentile(img, (1, 99))
    img = np.clip((img - minv) / (maxv - minv + 1e-8), 0, 1)

    # Return to uint8 BGR
    return (img * 255).astype(np.uint8)


def list_camera_formats():
    """Use v4l2-ctl to print supported camera formats and resolutions."""
    try:
        print("\n[INFO] Listing available camera formats:")
        subprocess.run(["v4l2-ctl", "--list-formats-ext"], check=False)
    except Exception:
        print("[WARN] Could not list camera formats (v4l2-ctl not installed).")
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        
def try_open_camera(index=0):
    """Try multiple codecs/backends until one works."""
    print("[INFO] Attempting to open webcam...")

    # Try several backend combinations
    backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    fourccs = [cv2.VideoWriter_fourcc(*'MJPG'),
               cv2.VideoWriter_fourcc(*'YUYV'),
               0]

    for backend in backends:
        for fourcc in fourccs:
            print(f"[INFO] Trying backend={backend}, fourcc={fourcc}...")
            cap = cv2.VideoCapture(index, backend)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            time.sleep(1.0)

            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"[SUCCESS] Opened camera with backend={backend}, fourcc={fourcc}")
                    return cap
                else:
                    print(f"[WARN] Camera opened but no valid frame (backend={backend}, fourcc={fourcc})")
            cap.release()
    return None

def get_latest_frame(cap):
    """
    Flush the entire camera buffer and return the newest frame.
    """
    # Completely reinitialize the camera connection
    cap.release()
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read frame after buffer flush")
    return cap, frame

def main():
    print("🎥 Starting automatic capture loop...")

    list_camera_formats()

    cap = try_open_camera()
    if not cap:
        print("❌ Could not open any working webcam configuration.")
        return

    print("[INFO] Warming up camera...")
    time.sleep(2.0)

    try:
        while True:
            try:
                cap, frame = get_latest_frame(cap)
                processed = preprocess_frame(frame)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(INBOX_DIR, f"capture_{ts}.jpg")
                cv2.imwrite(filename, frame)
                print(f"[CAPTURED + PREPROCESSED] {filename}")
            except Exception as e:
                print(f"[WARN] {e}")
            time.sleep(2)

    except KeyboardInterrupt:
        print("🛑 Stopping capture loop")

if __name__ == "__main__":
    main()
