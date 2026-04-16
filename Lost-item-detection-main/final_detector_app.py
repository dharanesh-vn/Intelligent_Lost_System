import cv2
from ultralytics import YOLO
import numpy as np
import joblib
from datetime import datetime
import csv
import os
import ollama
import json
import time
import pandas as pd
import os
os.environ["OLLAMA_NO_GPU"] = "1"

# --- CONFIGURATION ---
VIDEO_SOURCE = "test_video.avi" 
YOLO_MODEL_PATH = 'yolov8n.pt'
MLP_MODEL_PATH = 'mlp.pkl'
LOG_FILE = 'final_log.csv'
IMAGE_LOG_DIR = 'incident_images_final'
CAMERA_LOCATION = "MSc Aiml Department, Second Floor Classroom" 
OLLAMA_MODEL = 'llama3'
ITEM_CLASSES = ['backpack', 'handbag', 'suitcase', 'laptop']
PERSON_CLASS = 'person'
DECISION_THRESHOLD_SECONDS = 10

# --- LLaVA FUNCTION (WITH FINAL CONTEXTUAL PROMPT) ---
def generate_llava_report(image_path, item_class, location):
    print("\n--- Generating report using LLaMA3... ---")

    prompt = f"""
A {item_class} has been detected unattended in {location}.
Generate a short, helpful one-line notification for a college office.
"""

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{'role': 'user', 'content': prompt}]
        )

        report = response['message']['content'].strip()

        if not report:
            report = f"Notification: A {item_class} was found unattended in {location}."

        print("--- Report generated successfully ---")
        return report

    except Exception as e:
        print(f"Error: {e}")
        return f"Notification: A {item_class} was found unattended in {location}."

# --- INITIALIZATION ---
yolo = YOLO(YOLO_MODEL_PATH)
mlp = joblib.load(MLP_MODEL_PATH)
os.makedirs(IMAGE_LOG_DIR, exist_ok=True)
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        csv.writer(f).writerow(['Timestamp', 'Item', 'Location', 'Image_File', 'AI_Report'])

# --- STATE TRACKING ---
unattended_timer_start = None
last_item_info = None
alert_triggered = False

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"Error: Could not open video source '{VIDEO_SOURCE}'.")
    exit()
    
print("System armed. Starting detection...")

# --- MAIN LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream.")
        break

    results = yolo(frame, verbose=False)
    person_present = False
    item_info = None
    
    for box in results[0].boxes:
        class_name = yolo.names[int(box.cls[0])]
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if class_name == PERSON_CLASS:
            person_present = True
        elif class_name in ITEM_CLASSES and item_info is None:
            item_info = {'class': class_name, 'confidence': float(box.conf[0])}
            last_item_info = item_info

    # --- DECISION LOGIC ---
    if item_info and not person_present:
        if unattended_timer_start is None:
            unattended_timer_start = time.time()
        
        time_elapsed = time.time() - unattended_timer_start
        
        if time_elapsed > DECISION_THRESHOLD_SECONDS and not alert_triggered:
            feature_names = ['person_present', 'item_present', 'item_confidence', 'time_elapsed']
            mlp_input_data = pd.DataFrame([[0, 1, last_item_info['confidence'], time_elapsed]], columns=feature_names)
            
            prediction = mlp.predict(mlp_input_data)[0]
            
            if prediction == 1:
                alert_triggered = True
                print(f"\n>>> MLP ALERT: Unattended '{last_item_info['class']}' detected! <<<")
                
                ts = datetime.now()
                img_filename = f"{last_item_info['class']}_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"
                final_img_path = os.path.join(IMAGE_LOG_DIR, img_filename)
                cv2.imwrite(final_img_path, frame)
                
                ai_report = generate_llava_report(final_img_path, last_item_info['class'], CAMERA_LOCATION)
                
                with open(LOG_FILE, 'a', newline='') as f:
                    csv.writer(f).writerow([ts.strftime("%Y-%m-%d %H:%M:%S"), last_item_info['class'], CAMERA_LOCATION, img_filename, ai_report])
                
                print(f"Incident logged. AI Report: '{ai_report}'")
                cv2.putText(frame, "!!! ITEM FOUND !!!", (50, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 255), 2)

    elif person_present:
        unattended_timer_start = None
        alert_triggered = False

    cv2.imshow("Final Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("System shut down.")