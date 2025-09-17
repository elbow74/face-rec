# embedding_utils.py
# Utilities for loading models, extracting embeddings, and computing similarity 
import torch
from facenet_pytorch import InceptionResnetV1
import numpy as np

def load_facenet_model():
    model = InceptionResnetV1(pretrained='vggface2').eval()
    return model

def get_embedding(model, face_tensor):
    # face_tensor: numpy array (C, H, W), float32
    with torch.no_grad():
        tensor = torch.from_numpy(face_tensor).unsqueeze(0)  # (1, 3, 160, 160)
        emb = model(tensor).squeeze().numpy()
    return emb

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) 