# logger.py
# Utilities for logging events and sending alerts 

from dotenv import load_dotenv
import os
load_dotenv()

import smtplib
import ssl
from email.message import EmailMessage
from PIL import Image
from io import BytesIO
import cv2

sender_email = os.getenv('SENDER_EMAIL')
app_password = os.getenv('APP_PASSWORD')

to_email = "elton.h.yu@gmail.com"




def send_email_alert(name, face, image_path=None):
    # Email account credentials
    # Create the email
    msg = EmailMessage()
    msg["From"] = sender_email
    msg["To"] = to_email
    msg["Subject"] = 'Alert: Face Detected'
    msg.set_content(f'{name} has been detected')

    # Attach image if provided
    if face is not None:
        # Convert OpenCV BGR to RGB
        img_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        # Convert to PIL Image
        pil_img = Image.fromarray(img_rgb)
        # Save to BytesIO buffer (in-memory file)
        img_bytes = BytesIO()
        pil_img.save(img_bytes, format="JPEG")
        img_bytes.seek(0)  # Reset cursor to start

        # Attach as email image
        msg.add_attachment(img_bytes.read(), maintype="image", subtype="jpeg", filename="face.jpg")

    # Connect to Gmail SMTP server
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)
        print("[INFO] Email alert sent!")




