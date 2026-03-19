# recognize_faces.py

import cv2
import torch
import pickle
import numpy as np
from PIL import Image
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ---------------- #

THRESHOLD = 0.65        # Increase if false matches
CAMERA_INDEX = 0        # Try 1 if webcam not opening

# --------------------------------------- #

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------- LOAD MODEL ------------ #

model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# ---------------- LOAD DATA ------------- #

with open("embeddings/faces.pkl", "rb") as f:
    known_embeddings, known_labels = pickle.load(f)

print("Loaded", len(known_labels), "faces")

# ---------------- TRANSFORM ------------ #

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ---------------- FACE DETECTOR (HAAR) -- #

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Cannot load Haar cascade")

# --------------------------------------- #

def get_embedding(face):

    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(face)

    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model(img)

    return emb.cpu().numpy()


def recognize(face):

    emb = get_embedding(face)

    sims = cosine_similarity(emb, known_embeddings)

    idx = np.argmax(sims)

    score = sims[0][idx]

    if score > THRESHOLD:
        return known_labels[idx], score

    return "Unknown", score


# ---------------- START CAMERA ---------- #

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("❌ Cannot open camera. Try CAMERA_INDEX = 1")

print("📷 Camera started. Press ESC to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            continue

        name, score = recognize(face)

        # Draw box
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        label = f"{name} ({score:.2f})"

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Recognition", frame)

    # ESC to quit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
