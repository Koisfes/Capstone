import cv2
import os
import time
import shutil
import glob
from datetime import datetime

# ==========================
# CONFIGURATION
# ==========================
INBOX_DIR = "inbox"
TEST_IMAGES_DIR = "test_images"  # used if no webcam found
CAPTURE_INTERVAL = 5  # seconds between frames
MAX_IMAGES = 200  # optional limit to prevent clutter
SAVE_FORMAT = "jpg"  # jpg/png acceptable
RESOLUTION = (640, 480)  # reduce load for small boards

# ==========================
# SETUP
# ==========================
os.makedirs(INBOX_DIR, exist_ok=True)
if not os.path.exists(TEST_IMAGES_DIR):
    os.makedirs(TEST_IMAGES_DIR)

def timestamped_filename():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"capture_{ts}.{SAVE_FORMAT}"

# ==========================
# MAIN CAPTURE LOOP
# ==========================
def capture_from_camera():
    print("[INFO] Attempting to open webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[WARN] Webcam not found or cannot be opened. Switching to test image mode.")
        cap.release()
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
    cap.set(cv2.CAP_PROP_FPS, 10)

    print("[INFO] Webcam opened successfully.")
    print("[INFO] Starting automatic capture loop. Press Ctrl+C to stop.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame not captured properly.")
                time.sleep(1)
                continue

            filename = os.path.join(INBOX_DIR, timestamped_filename())
            cv2.imwrite(filename, frame)
            print(f"[SAVE] {filename}")

            # Optional cleanup (to avoid inbox overflow)
            existing = sorted(glob.glob(os.path.join(INBOX_DIR, f"*.{SAVE_FORMAT}")))
            if len(existing) > MAX_IMAGES:
                for old in existing[:-MAX_IMAGES]:
                    os.remove(old)

            time.sleep(CAPTURE_INTERVAL)
    except KeyboardInterrupt:
        print("\n[STOP] Capture loop interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return True


# ==========================
# FALLBACK: TEST IMAGE MODE
# ==========================
def test_image_mode():
    print("[INFO] Using test image mode (no webcam available).")
    while True:
        test_images = glob.glob(os.path.join(TEST_IMAGES_DIR, "*"))
        if not test_images:
            print("[WARN] No test images found. Add some to 'test_images/' folder.")
            time.sleep(5)
            continue

        src = test_images[int(time.time()) % len(test_images)]
        dest = os.path.join(INBOX_DIR, timestamped_filename())
        shutil.copy(src, dest)
        print(f"[COPY] {src} → {dest}")
        time.sleep(CAPTURE_INTERVAL)


# ==========================
# ENTRY POINT
# ==========================
def main():
    print("[INFO] Starting capture service...")
    success = capture_from_camera()
    if not success:
        test_image_mode()


if __name__ == "__main__":
    main()
