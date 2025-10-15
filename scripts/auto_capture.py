import cv2
import os
import time
import datetime
import subprocess

INBOX_DIR = os.path.join(os.getcwd(), "inbox")
os.makedirs(INBOX_DIR, exist_ok=True)

def list_camera_formats():
    """Use v4l2-ctl to print supported camera formats and resolutions."""
    try:
        print("\n[INFO] Listing available camera formats:")
        subprocess.run(["v4l2-ctl", "--list-formats-ext"], check=False)
    except Exception:
        print("[WARN] Could not list camera formats (v4l2-ctl not installed).")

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
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Frame not captured properly.")
                time.sleep(0.5)
                continue

            # Save every few seconds
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
            path = os.path.join(INBOX_DIR, filename)
            cv2.imwrite(path, frame)
            print(f"[INFO] Saved: {path}")

            time.sleep(5)

    except KeyboardInterrupt:
        print("🛑 Stopping capture loop")

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
