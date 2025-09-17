# register.py
# Script to register new users by capturing face images and storing embeddings

import os
import glob
import pickle
import cv2

#import helper functions
from utils.face_utils import detect_and_crop_face, preprocess_face
from utils.embedding_utils import load_facenet_model, get_embedding
from facenet_pytorch import MTCNN
import torch

mtcnn = MTCNN(keep_all=False, device='cuda' if torch.cuda.is_available() else 'cpu')

#define data directory and embeddings path
DATA_DIR = 'data'
EMBEDDINGS_PATH = os.path.join(DATA_DIR, 'embeddings.pkl')

#load embeddings from file or create new dictionary
def load_embeddings(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return {}

#save embeddings to file
def save_embeddings(embeddings, path):
    with open(path, 'wb') as f:
        pickle.dump(embeddings, f)


def main():
    name = input('Enter the name to register: ').strip()
    folder = input('Enter the path to the folder of face images: ').strip()

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    #load existing embeddings or create new dictionary
    embeddings = load_embeddings(EMBEDDINGS_PATH)
    if name in embeddings:
        print(f"[INFO] Name '{name}' already exists. Overwriting previous embeddings.")
        embeddings[name] = []
    else:
        embeddings[name] = []


    model = load_facenet_model()

    image_paths = glob.glob(os.path.join(folder, '*'))
    total = 0
    saved = 0

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f'[WARN] Could not read image: {img_path}')
            continue
        face = detect_and_crop_face(img, mtcnn)
        if face is None:
            print(f'[WARN] No face detected in: {img_path}')
            continue
        face_pp = preprocess_face(face)
        emb = get_embedding(model, face_pp)
        embeddings[name].append(emb)
        saved += 1
        print(f'[INFO] Processed: {img_path}')
        total += 1
        print("processed image")

    save_embeddings(embeddings, EMBEDDINGS_PATH)
    print(f'\n[SUMMARY] Processed {len(image_paths)} images. Saved {saved} valid face embeddings for "{name}".')

if __name__ == '__main__':
    main()