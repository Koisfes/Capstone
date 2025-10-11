# scripts/utils/image_utils.py
import os
import shutil

def clear_temp_crops(path="temp_crops"):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    print("Temporary crop folder cleared.")
