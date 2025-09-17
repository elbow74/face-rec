# face_utils.py
# Utilities for face detection, alignment, and preprocessing 
import cv2
import numpy as np
from facenet_pytorch import MTCNN


def detect_and_crop_face(image, mtcnn):
    # image: numpy array (BGR)
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb_img)
    if boxes is not None and len(boxes) > 0:
        x1, y1, x2, y2 = [int(b) for b in boxes[0]]
        face = image[y1:y2, x1:x2]
        return face
    return None

def preprocess_face(face_img):
    # Resize to 160x160, convert to float32, scale to [0,1], transpose to CHW
    face = cv2.resize(face_img, (160, 160))
    face = face.astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))  # HWC to CHW
    return face 