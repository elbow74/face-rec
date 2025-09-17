# Real-Time Face Recognition + Alert System

## Overview

A Python-based real-time face recognition and alert system using webcam, MTCNN for face detection, and FaceNet for face embeddings. Logs known users and saves unknown faces for review.

## Features

- Real-time face detection and recognition
- Register new users with multiple images
- Cosine similarity for recognition
- Logging and alerting for known/unknown faces

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main loop:
   ```bash
   python main.py
   ```

## Folder Structure

```
face_recognition_project/
├── main.py
├── register.py
├── recognize.py
├── utils/
│   ├── face_utils.py
│   ├── embedding_utils.py
│   └── logger.py
├── data/
│   ├── embeddings.pkl
│   └── unknown_faces/
├── requirements.txt
└── README.md
```
