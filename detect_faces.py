# detect_faces.py
"""
Robust face detector:
 - Try multiple ways to import MediaPipe FaceDetection (handles weird installs)
 - If MediaPipe FaceDetection is available, use it (preferred)
 - Otherwise fall back to OpenCV Haar cascade (still works)
Outputs cropped faces to `detected_faces/` (or `detected_faces_haar/` if falling back).
"""

import os
import sys
import cv2
import importlib
from tqdm import tqdm
from typing import Optional

DATASET_DIR = "dataset"
OUTPUT_DIR = "detected_faces"          # used when MediaPipe works
OUTPUT_DIR_HAAR = "detected_faces_haar"  # used when falling back to Haar cascade

# Helper: clamp coordinates
def clamp(v, lo, hi):
    return max(lo, min(v, hi))

# --- Step 1: Basic environment debug info (prints, harmless) ---
print("Python executable:", sys.executable)
try:
    import mediapipe as mp_debug
    print("mediapipe import succeeded for debug check.")
    print("mediapipe.__file__:", getattr(mp_debug, "__file__", "<no file>"))
    print("mediapipe.__version__:", getattr(mp_debug, "__version__", "<no version>"))
except Exception as e:
    print("mediapipe import failed at debug check (that's OK, we will try other imports).")
    print("Debug import error:", str(e))

# --- Step 2: Try to import MediaPipe FaceDetection from several possible module paths ---
candidate_paths = [
    "mediapipe.solutions.face_detection",
    "mediapipe.python.solutions.face_detection",
    "mediapipe.face_detection",
    "mediapipe.modules.face_detection",           # less likely but harmless to try
    "mediapipe._framework_bindings",              # unlikely; kept for completeness
]

FaceDetectionClass = None
found_path = None
for p in candidate_paths:
    try:
        mod = importlib.import_module(p)
        # try to get FaceDetection symbol
        FaceDetectionClass = getattr(mod, "FaceDetection", None)
        if FaceDetectionClass is not None:
            found_path = p
            break
    except Exception:
        # ignore and try next candidate
        continue

# Another attempt: sometimes mp.solutions exists but not attached to top-level
if FaceDetectionClass is None:
    try:
        import mediapipe as mp
        # Attempt to import the submodule directly via import_module and then getattr on parent
        try:
            sub = importlib.import_module("mediapipe.solutions.face_detection")
            FaceDetectionClass = getattr(sub, "FaceDetection", None)
            if FaceDetectionClass:
                found_path = "mediapipe.solutions.face_detection (via import_module)"
        except Exception:
            pass
    except Exception:
        pass

# --- Step 3: If we found a FaceDetection class, use MediaPipe flow ---
if FaceDetectionClass:
    print(f"Using MediaPipe FaceDetection from: {found_path}")
    detector = FaceDetectionClass(model_selection=0, min_detection_confidence=0.55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Detecting faces with MediaPipe. Output folder:", OUTPUT_DIR)

    for person in os.listdir(DATASET_DIR):
        person_path = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_path):
            continue

        save_dir = os.path.join(OUTPUT_DIR, person)
        os.makedirs(save_dir, exist_ok=True)

        for img_name in tqdm(os.listdir(person_path), desc=person):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                # skip unreadable files
                continue

            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            try:
                result = detector.process(rgb)
            except Exception as e:
                # If MediaPipe crashes on a particular image, skip it and continue
                print(f"Warning: MediaPipe failed on {img_path}: {e}")
                continue

            if not result or not getattr(result, "detections", None):
                continue

            for i, det in enumerate(result.detections):
                # relative bounding box
                rbox = det.location_data.relative_bounding_box
                x = int(rbox.xmin * w)
                y = int(rbox.ymin * h)
                bw = int(rbox.width * w)
                bh = int(rbox.height * h)

                # small padding
                pad_x = max(4, int(0.1 * bw))
                pad_y = max(4, int(0.1 * bh))

                x1 = clamp(x - pad_x, 0, w - 1)
                y1 = clamp(y - pad_y, 0, h - 1)
                x2 = clamp(x + bw + pad_x, 0, w - 1)
                y2 = clamp(y + bh + pad_y, 0, h - 1)

                if x2 <= x1 or y2 <= y1:
                    continue

                face = img[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                base = os.path.splitext(img_name)[0]
                out_name = f"{base}_{i}.jpg"
                out_path = os.path.join(save_dir, out_name)
                cv2.imwrite(out_path, face)

    print("✅ MediaPipe detection finished. Check:", OUTPUT_DIR)

else:
    # --- Step 4: FALLBACK to OpenCV Haar cascade (works reliably) ---
    print("Could not find MediaPipe FaceDetection class using tried import paths.")
    print("Falling back to OpenCV Haar cascade for detection (slower/less accurate but works).")
    os.makedirs(OUTPUT_DIR_HAAR, exist_ok=True)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade at: " + cascade_path)

    for person in os.listdir(DATASET_DIR):
        person_path = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_path):
            continue

        save_dir = os.path.join(OUTPUT_DIR_HAAR, person)
        os.makedirs(save_dir, exist_ok=True)

        for img_name in tqdm(os.listdir(person_path), desc=person):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

            for i, (x, y, w, h) in enumerate(faces):
                padx = max(4, int(0.15 * w))
                pady = max(4, int(0.15 * h))
                x1 = clamp(x - padx, 0, img.shape[1] - 1)
                y1 = clamp(y - pady, 0, img.shape[0] - 1)
                x2 = clamp(x + w + padx, 0, img.shape[1] - 1)
                y2 = clamp(y + h + pady, 0, img.shape[0] - 1)

                face = img[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                base = os.path.splitext(img_name)[0]
                out_name = f"{base}_{i}.jpg"
                out_path = os.path.join(save_dir, out_name)
                cv2.imwrite(out_path, face)

    print("✅ Haar cascade detection finished. Check:", OUTPUT_DIR_HAAR)

# End of script
