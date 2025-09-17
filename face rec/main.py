import cv2
import torch
from facenet_pytorch import MTCNN
import numpy as np
import os
from utils.face_utils import preprocess_face
from utils.embedding_utils import load_facenet_model, get_embedding
from recognize import recognize_face, load_embeddings
from utils.logger import send_email_alert


# Initialize MTCNN for face detection
mtcnn = MTCNN(keep_all=True, device='cuda' if torch.cuda.is_available() else 'cpu')

# Load FaceNet model
facenet_model = load_facenet_model()

# Load embeddings database
EMBEDDINGS_PATH = os.path.join('data', 'embeddings.pkl')
if os.path.exists(EMBEDDINGS_PATH):
    embeddings_db = load_embeddings(EMBEDDINGS_PATH)
else:
    embeddings_db = {}

# Centroid tracking
tracked_centroids = []  # List of (centroid, recognized_name)
max_distance = 200  # pixels

# Open webcam
cap = cv2.VideoCapture(0)

print("[INFO] Starting webcam. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to grab frame")
        break

    # Convert BGR (OpenCV) to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    detect_result = mtcnn.detect(rgb_frame)
    if isinstance(detect_result, tuple) and len(detect_result) == 2:
        boxes, _ = detect_result
    elif isinstance(detect_result, tuple) and len(detect_result) == 3:
        boxes, _, _ = detect_result
    else:
        boxes = None

    new_tracked_centroids = []
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = [int(b) for b in box]
            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
            recognized_name = None
            # Try to match to previous centroids
            for prev_centroid, prev_name in tracked_centroids:
                if np.linalg.norm(np.array(centroid) - np.array(prev_centroid)) < max_distance:
                    recognized_name = prev_name
                    break
            if recognized_name is None:
                # New face, run recognition
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                try:
                    face_pp = preprocess_face(face_crop)
                    emb = get_embedding(facenet_model, face_pp)
                    if embeddings_db:
                        recognized_name, _ = recognize_face(emb, embeddings_db)
                        send_email_alert(recognized_name, face_crop)
                    else:
                        recognized_name = "Unknown"
                except Exception as e:
                    print(f"[WARN] Could not process face: {e}")
                    recognized_name = "Unknown"
            new_tracked_centroids.append((centroid, recognized_name))
            # Draw rectangle and name
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                recognized_name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                2
            )
    tracked_centroids = new_tracked_centroids

    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows() 