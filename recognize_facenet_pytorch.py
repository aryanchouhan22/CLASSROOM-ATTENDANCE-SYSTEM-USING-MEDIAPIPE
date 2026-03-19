"""
recognize_facenet_pytorch.py

- Builds embeddings from dataset/<PersonName>/*.jpg
- Runs detection+recognition on images in test_dir (default same as dataset)
- Saves annotated images to out_dir preserving folder structure

Usage:
    python recognize_facenet_pytorch.py --dataset ./dataset --test_dir ./dataset --out_dir ./recognized --threshold 0.9
"""

import os
import glob
import argparse
from PIL import Image
import numpy as np
import cv2
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")

def find_images(root):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    return sorted(files)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def build_known_embeddings(dataset_dir, mtcnn_single, resnet, device):
    known_embeddings = []
    known_names = []

    people = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    print("Found people:", people)

    for person in people:
        person_dir = os.path.join(dataset_dir, person)
        imgs = find_images(person_dir)
        if not imgs:
            print(f"  - no images for {person}, skipping")
            continue

        for p in imgs:
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print("Cannot open", p, e)
                continue

            # Detect and crop (single best face)
            face_tensor = mtcnn_single(img)  # returns tensor or None

            if face_tensor is None:
                print("  - no face detected in", p)
                continue

            # If returned tensor is batched, take first
            if isinstance(face_tensor, torch.Tensor) and face_tensor.ndim == 4:
                face_tensor = face_tensor[0]

            # compute embedding
            with torch.no_grad():
                face_tensor = face_tensor.unsqueeze(0).to(device)  # (1,3,160,160)
                embedding = resnet(face_tensor).cpu().numpy()[0]
                # L2-normalize
                embedding = embedding / np.linalg.norm(embedding)
                known_embeddings.append(embedding)
                known_names.append(person)
        print(f"Built embeddings for {person}")

    print(f"Total known embeddings: {len(known_embeddings)}")
    if len(known_embeddings) == 0:
        return np.empty((0,512)), []
    return np.array(known_embeddings), known_names

def recognize_images(known_embeddings, known_names, mtcnn_all, resnet, device, test_dir, out_dir, threshold):
    ensure_dir(out_dir)
    annotated_dir = os.path.join(out_dir, "annotated")
    ensure_dir(annotated_dir)

    image_paths = find_images(test_dir)
    if not image_paths:
        print("No images found in", test_dir)
        return

    for img_path in image_paths:
        rel = os.path.relpath(img_path, test_dir)
        rel_dir = os.path.dirname(rel)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print("Cannot open", img_path, e)
            continue

        # Detect boxes (list of [x1,y1,x2,y2]) and probabilities
        boxes, probs = mtcnn_all.detect(img)

        # get cropped face tensors (the call returns tensors when keep_all=True on creation)
        faces_batch = None
        try:
            faces_batch = mtcnn_all(img)  # do NOT pass keep_all here; created with keep_all=True
        except Exception as e:
            # fallback: skip embedding step if mtcnn_all(img) fails
            print("Warning: mtcnn_all(img) failed for", img_path, "->", e)
            faces_batch = None

        annotated = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        if boxes is None or len(boxes) == 0:
            # no faces - save annotated (unchanged)
            out_path = os.path.join(annotated_dir, rel)
            ensure_dir(os.path.dirname(out_path))
            cv2.imwrite(out_path, annotated)
            print("Saved (no faces):", out_path)
            continue

        # Normalize faces_batch into a numpy array of shape (n,3,160,160)
        faces_np = None
        if faces_batch is None:
            # We have boxes but couldn't get face tensors — fall back to cropping via PIL/OpenCV
            crops = []
            w, h = img.size
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                crop = img.crop((x1, y1, x2, y2)).resize((160,160))
                crop_arr = np.asarray(crop).transpose(2,0,1).astype(np.float32) / 255.0
                crops.append(crop_arr)
            if len(crops) > 0:
                faces_np = np.stack(crops, axis=0)
        else:
            # faces_batch may be:
            # - torch.Tensor shape (n,3,160,160)
            # - torch.Tensor shape (3,160,160) single -> need unsqueeze
            # - list of tensors -> stack
            if isinstance(faces_batch, list):
                faces_tensor = torch.stack(faces_batch).to('cpu')
            elif isinstance(faces_batch, torch.Tensor):
                faces_tensor = faces_batch.cpu()
                if faces_tensor.ndim == 3:
                    faces_tensor = faces_tensor.unsqueeze(0)
            else:
                faces_tensor = None

            if faces_tensor is not None:
                faces_np = faces_tensor.numpy()

        # If still none, skip this image
        if faces_np is None:
            print("Could not obtain face tensors for", img_path, "- skipping.")
            continue

        # For each detected box, compute embedding and match
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in box]
            if i >= faces_np.shape[0]:
                # mismatch - skip this face
                continue

            face_arr = faces_np[i]  # shape (3,160,160)
            # convert to torch tensor for resnet
            face_t = torch.tensor(face_arr).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = resnet(face_t).cpu().numpy()[0]
                emb = emb / np.linalg.norm(emb)

            name = "Unknown"
            score = None
            if known_embeddings.size > 0:
                dists = np.linalg.norm(known_embeddings - emb, axis=1)
                best_idx = int(np.argmin(dists))
                score = float(dists[best_idx])
                if score < threshold:
                    name = known_names[best_idx]

            # annotate
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
            label = f"{name}" + (f" ({score:.2f})" if score is not None else "")
            cv2.putText(annotated, label, (x1, max(15, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        out_path = os.path.join(annotated_dir, rel)
        ensure_dir(os.path.dirname(out_path))
        cv2.imwrite(out_path, annotated)
        print("Saved:", out_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="./dataset", help="Dataset root (subfolders per person).")
    parser.add_argument("--test_dir", type=str, default="./dataset", help="Images to run recognition on.")
    parser.add_argument("--out_dir", type=str, default="./recognized", help="Output folder.")
    parser.add_argument("--threshold", type=float, default=0.9, help="Euclidean distance threshold (lower = stricter). Try 0.8-1.1")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu' or 'cuda'")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print("Using device:", device)

    # Initialize two MTCNNs:
    # - mtcnn_single: for building dataset embeddings (single face)
    # - mtcnn_all: for detecting and extracting all faces in test images
    mtcnn_single = MTCNN(image_size=160, margin=14, keep_all=False, device=device)
    mtcnn_all = MTCNN(image_size=160, margin=14, keep_all=True, device=device)

    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    print("Building known embeddings from:", args.dataset)
    known_embeddings, known_names = build_known_embeddings(args.dataset, mtcnn_single, resnet, device)
    if known_embeddings.size == 0:
        print("No known embeddings found, exiting.")
        return

    recognize_images(known_embeddings, known_names, mtcnn_all, resnet, device, args.test_dir, args.out_dir, args.threshold)
    print("Done. Check:", args.out_dir)

if __name__ == "__main__":
    main()
