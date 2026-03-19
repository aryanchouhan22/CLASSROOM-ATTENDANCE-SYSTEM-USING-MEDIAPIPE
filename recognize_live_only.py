# recognize_live_only.py
# Hardened recognition: robust MiniVision instantiation + stricter liveness policy
# - Only recognizes after several consecutive "live" frames per tracked face
# - If MiniVision available, uses it (preferred). If not, uses stronger heuristic.
# - Run from project root (model_smart_classroom)

import os, sys, time, cv2, pickle, numpy as np
from PIL import Image
from collections import deque

import torch
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity

# -------- CONFIG --------
CAMERA_INDEX = 0
RECOG_THRESHOLD = 0.65        # similarity to consider match
SPOOF_THRESHOLD = 0.5         # MiniVision: score >= => fake (from your test)
MIN_FACE_SIZE = 80

# Heuristic params
BUFFER_LEN = 10
MOTION_THRESHOLD = 6.0
LIVENESS_THRESHOLD = 0.55    # higher than before to be stricter
CONSECUTIVE_LIVE_REQUIRED = 3
EMBED_COMPUTE_INTERVAL = 4
MAX_TRACK_AGE = 2.0
# ------------------------

# ensure path
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# prepare MiniVision path
MINIVISION_PATH = os.path.join(os.getcwd(), "Silent-Face-Anti-Spoofing")
if MINIVISION_PATH not in sys.path:
    sys.path.insert(0, MINIVISION_PATH)

minivision_available = False
anti_spoof = None

# Try to import and instantiate Robustly (change cwd to repo while instantiating so relative paths resolve)
orig_cwd = os.getcwd()
if os.path.isdir(MINIVISION_PATH):
    try:
        from src.anti_spoof_predict import AntiSpoofPredict  # type: ignore
        # attempt various constructor patterns while inside minivision folder
        try:
            os.chdir(MINIVISION_PATH)
            inst = None
            tried = []
            candidate_args = [
                (0,), (), (0, "resources"), ("resources",), ("resources", 0)
            ]
            for args in candidate_args:
                try:
                    inst = AntiSpoofPredict(*args)
                    break
                except Exception as e:
                    tried.append((args, str(e)))
                    inst = None
            if inst is not None:
                anti_spoof = inst
                minivision_available = True
                print("✅ MiniVision Anti-Spoof instantiated successfully.")
            else:
                print("⚠ MiniVision present but instantiation failed for tried signatures (see examples):")
                for a, msg in tried[:5]:
                    print("   tried", a, "->", msg.splitlines()[0] if msg else msg)
        finally:
            os.chdir(orig_cwd)
    except Exception as e:
        print("⚠ MiniVision import failed:", str(e))
        minivision_available = False
else:
    print("MiniVision folder not found; continuing with heuristic liveness only.")

# -------- FaceNet / embeddings --------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

EMBED_PATH = "embeddings/faces.pkl"
if not os.path.exists(EMBED_PATH):
    raise FileNotFoundError(f"{EMBED_PATH} missing — run train_embeddings.py first.")

with open(EMBED_PATH, "rb") as f:
    known_embeddings, known_labels = pickle.load(f)
known_embeddings = np.array(known_embeddings)
print("Loaded", len(known_labels), "known faces.")

# -------- detector & helpers --------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if face_cascade.empty():
    raise RuntimeError("Haar cascade failed to load.")

eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

def get_embedding(face_bgr):
    img = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = facenet(t)
    return emb.cpu().numpy()

# heuristic helpers
def crop_gray_and_norm(face_img, size=(96,96)):
    g = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)
    g = g.astype("float32")
    mean, std = g.mean(), g.std()
    if std < 1e-6: std = 1.0
    return (g - mean) / std

def corr_between(a,b):
    a_flat, b_flat = a.ravel(), b.ravel()
    return float(np.dot(a_flat, b_flat) / len(a_flat))

def compute_motion_score(centers):
    if len(centers) < 2: return 0.0
    arr = np.array(centers)
    std_xy = arr.std(axis=0).mean()
    return np.clip(std_xy / MOTION_THRESHOLD, 0.0, 1.0)

def compute_appearance_score(crops):
    if len(crops) < 2: return 0.0
    corrs = []
    for i in range(1, len(crops)):
        try:
            corrs.append(corr_between(crops[i-1], crops[i]))
        except Exception:
            pass
    if not corrs: return 0.0
    avg_corr = np.mean(corrs)   # 1.0 = identical
    return np.clip(1.0 - avg_corr, 0.0, 1.0)

def compute_heuristic_liveness(track):
    centers = list(track["centers"])
    crops = list(track["crops"])
    eyes = list(track["eye_flags"])
    motion = compute_motion_score(centers)
    appearance = compute_appearance_score(crops)
    eye_rate = np.mean(eyes) if len(eyes) > 0 else 0.0
    # stronger weighting to appearance+motion
    liveness_score = 0.45 * motion + 0.45 * appearance + 0.10 * eye_rate
    return float(np.clip(liveness_score, 0.0, 1.0))

# miniVision wrapper safe call
def run_minivision_predict(face_bgr):
    if anti_spoof is None:
        return None, None
    try:
        # try image directly first
        try:
            res = anti_spoof.predict(face_bgr)
        except Exception:
            tmp = "_tmp_miniv.jpg"
            cv2.imwrite(tmp, face_bgr)
            try:
                res = anti_spoof.predict(tmp)
            finally:
                try: os.remove(tmp)
                except: pass
        # interpret result
        score = None
        if isinstance(res, dict):
            for k in ("score", "pred", "prob", "probability"):
                if k in res:
                    score = float(res[k]); break
            if score is None:
                vals = list(res.values())
                if vals: score = float(vals[0])
        elif isinstance(res, (list, tuple, np.ndarray)):
            if len(res) > 0: score = float(res[0])
        else:
            try: score = float(res)
            except: score = None
        if score is None:
            return None, None
        is_live = (score < SPOOF_THRESHOLD)   # based on test: higher => fake
        return float(score), bool(is_live)
    except Exception as e:
        print("MiniVision predict error:", e)
        return None, None

# ---------------- tracker ----------------
tracks = {}   # id -> dict
next_id = 0

# ---------------- camera loop ----------------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera.")

print("Camera started. Press ESC to quit.")
last_cleanup = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    dets = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE))

    # matching by centroid (simple greedy)
    det_centers = [(int(x+w/2), int(y+h/2)) for (x,y,w,h) in dets]
    track_ids = list(tracks.keys())
    matches = [None] * len(dets)
    if det_centers and track_ids:
        track_centers = [tracks[t]["centers"][-1] for t in track_ids]
        D = np.zeros((len(track_centers), len(det_centers)), dtype=np.float32)
        for i, tc in enumerate(track_centers):
            for j, dc in enumerate(det_centers):
                D[i,j] = np.linalg.norm(np.array(tc) - np.array(dc))
        mask = np.where(np.isfinite(D), D, np.inf)
        for _ in range(min(mask.shape[0], mask.shape[1])):
            idx = int(np.argmin(mask))
            i, j = np.unravel_index(idx, mask.shape)
            if not np.isfinite(mask[i,j]) or mask[i,j] > 80:
                break
            matches[j] = track_ids[i]
            mask[i,:] = np.inf; mask[:,j] = np.inf

    used = set()
    for di, (x,y,w,h) in enumerate(dets):
        cx, cy = det_centers[di]
        tid = matches[di]
        ex1 = max(x + int(0.15*w), 0); ey1 = max(y + int(0.15*h), 0)
        ex2 = min(x + int(0.85*w), frame.shape[1]-1); ey2 = min(y + int(0.55*h), frame.shape[0]-1)
        roi_gray = gray[ey1:ey2, ex1:ex2] if (ey2>ey1 and ex2>ex1) else None
        eye_flag = 0
        if roi_gray is not None and roi_gray.size>0:
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(10,10))
            if len(eyes) > 0:
                eye_flag = 1

        pad = int(0.05 * w)
        x1 = max(0, x-pad); y1 = max(0, y-pad); x2 = min(frame.shape[1]-1, x+w+pad); y2 = min(frame.shape[0]-1, y+h+pad)
        face_crop = frame[y1:y2, x1:x2].copy()

        now = time.time()
        if tid is None:
            tid = next_id; next_id += 1
            tracks[tid] = {
                "id": tid,
                "last_seen": now,
                "centers": deque(maxlen=BUFFER_LEN),
                "crops": deque(maxlen=BUFFER_LEN),
                "eye_flags": deque(maxlen=BUFFER_LEN),
                "frames": 0,
                "live_frames": 0,
                "last_embedding": None,
                "last_embed_time": 0.0
            }

        t = tracks[tid]
        t["last_seen"] = now
        t["centers"].append((cx, cy))
        try:
            t["crops"].append(crop_gray_and_norm(face_crop))
        except Exception:
            pass
        t["eye_flags"].append(eye_flag)
        t["frames"] += 1
        used.add(tid)

        # decision: prefer MiniVision if available
        miniv_score, miniv_live = None, None
        if minivision_available:
            try:
                miniv_score, miniv_live = run_minivision_predict(face_crop)
            except Exception as e:
                print("MiniVision runtime error:", e)
                miniv_score, miniv_live = None, None

        # compute heuristic as backup
        heuristic_score = compute_heuristic_liveness(t)

        # Final per-frame live decision:
        # - If miniVision says live -> live
        # - Else require heuristic_score >= LIVENESS_THRESHOLD AND motion+appearance+eye support
        motion_s = compute_motion_score(list(t["centers"]))
        appearance_s = compute_appearance_score(list(t["crops"]))
        eye_rate = float(np.mean(list(t["eye_flags"]))) if len(t["eye_flags"])>0 else 0.0

        if miniv_live is not None:
            is_live_frame = bool(miniv_live)
            reason = f"miniv({miniv_score:.2f})" if miniv_score is not None else "miniv"
        else:
            # require stronger evidence: heuristic high AND (motion and appearance and some eye)
            strong_checks = (heuristic_score >= LIVENESS_THRESHOLD) and (motion_s >= 0.15) and (appearance_s >= 0.15)
            # also accept when eye blinks appear (eye_rate > small threshold)
            strong_checks = strong_checks or (eye_rate >= 0.15 and heuristic_score >= (LIVENESS_THRESHOLD - 0.1))
            is_live_frame = bool(strong_checks)
            reason = f"heur({heuristic_score:.2f},m{motion_s:.2f},a{appearance_s:.2f},e{eye_rate:.2f})"

        # consecutive live logic
        if is_live_frame:
            t["live_frames"] = t.get("live_frames", 0) + 1
        else:
            t["live_frames"] = 0

        # recognition allowed only after consecutive live frames
        recognized_name = "Unknown"
        recognized_score = 0.0
        allow_recog = (t["live_frames"] >= CONSECUTIVE_LIVE_REQUIRED)

        if allow_recog:
            # compute embedding periodically
            if (t["last_embedding"] is None) or (time.time() - t["last_embed_time"] > EMBED_COMPUTE_INTERVAL):
                try:
                    emb = get_embedding(face_crop)
                    t["last_embedding"] = emb
                    t["last_embed_time"] = time.time()
                except Exception as e:
                    print("Embedding failed:", e)
            if t["last_embedding"] is not None:
                sims = cosine_similarity(t["last_embedding"], known_embeddings)
                idx = int(np.argmax(sims))
                recognized_score = float(sims[0, idx])
                if recognized_score >= RECOG_THRESHOLD:
                    recognized_name = known_labels[idx]
                else:
                    recognized_name = "Unknown"

        # draw
        x0,y0,w0,h0 = x,y,w,h
        if t["live_frames"] < CONSECUTIVE_LIVE_REQUIRED:
            box_color = (0,0,255)  # red until live confirmed
        else:
            box_color = (0,255,0) if recognized_name != "Unknown" else (0,165,255)

        cv2.rectangle(display, (x0,y0), (x0+w0, y0+h0), box_color, 2)
        label_top = f"{recognized_name}"
        label_bottom = f"{reason} liveCnt:{t['live_frames']} sim:{recognized_score:.2f}"
        cv2.putText(display, label_top, (x0, y0-22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
        cv2.putText(display, label_bottom, (x0, y0-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

    # cleanup stale tracks
    now = time.time()
    if now - last_cleanup > 1.0:
        stale = [tid for tid, tt in list(tracks.items()) if now - tt["last_seen"] > MAX_TRACK_AGE]
        for tid in stale: del tracks[tid]
        last_cleanup = now

    cv2.imshow("Live Recognition (hardened)", display)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
