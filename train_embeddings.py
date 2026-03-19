# train_embeddings.py

import os
import torch
import pickle
import numpy as np
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms

# ---------------- PATHS ---------------- #

DATA_DIR = "detected_faces_haar"   # IMPORTANT: Haar output
SAVE_DIR = "embeddings"

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DEVICE ---------------- #

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------- MODEL ---------------- #

model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# ---------------- TRANSFORM ------------ #

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ---------------- STORAGE -------------- #

embeddings = []
labels = []

print("🧠 Training embeddings...")

for person in os.listdir(DATA_DIR):

    person_dir = os.path.join(DATA_DIR, person)

    if not os.path.isdir(person_dir):
        continue

    for img_name in tqdm(os.listdir(person_dir), desc=person):

        img_path = os.path.join(person_dir, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            continue

        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            emb = model(img)

        embeddings.append(emb.cpu().numpy()[0])
        labels.append(person)

# Convert to numpy
embeddings = np.array(embeddings)

# Save
save_path = os.path.join(SAVE_DIR, "faces.pkl")

with open(save_path, "wb") as f:
    pickle.dump((embeddings, labels), f)

print("✅ Embeddings saved to:", save_path)
print("Total faces trained:", len(labels))
