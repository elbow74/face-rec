# recognize.py
# Logic for embedding extraction and similarity comparison

import pickle
import numpy as np
from utils.embedding_utils import cosine_similarity

THRESHOLD = 0.7  # You may want to tune this
EMBEDDINGS_PATH = 'data/embeddings.pkl'


def load_embeddings(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def recognize_face(new_embedding, embeddings_dict, threshold=THRESHOLD):
    best_person = None
    best_score = -1
    for name, emb_list in embeddings_dict.items():
        scores = [cosine_similarity(new_embedding, emb) for emb in emb_list]
        max_score = max(scores) if scores else -1
        if max_score > best_score:
            best_score = max_score
            best_person = name
    if best_score >= threshold:
        return best_person, best_score
    else:
        return "unknown", best_score




    