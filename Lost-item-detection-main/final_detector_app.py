import streamlit as st
import cv2
from ultralytics import YOLO
import joblib
from datetime import datetime
import csv
import os
import ollama
import time
import pandas as pd
import tempfile
import subprocess

YOLO_MODEL_PATH = 'yolov8n.pt'
MLP_MODEL_PATH = 'mlp.pkl'
LOG_FILE = 'final_log.csv'
IMAGE_LOG_DIR = 'incident_images_final'
CAMERA_LOCATION = "MSc DCS Department, Second Floor Classroom"
OLLAMA_MODEL = 'llama3'
FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"

ITEM_CLASSES = ['backpack', 'handbag', 'suitcase', 'laptop']
PERSON_CLASS = 'person'
DECISION_THRESHOLD_SECONDS = 10

# Normalize similar classes
CLASS_MAP = {
    'backpack': 'bag',
    'handbag': 'bag',
    'suitcase': 'bag',
    'laptop': 'laptop'
}

os.makedirs(IMAGE_LOG_DIR, exist_ok=True)

# LOAD MODELS
@st.cache_resource
def load_models():
    yolo = YOLO(YOLO_MODEL_PATH)
    mlp = joblib.load(MLP_MODEL_PATH)
    return yolo, mlp

yolo, mlp = load_models()

# VIDEO CONVERSION
def convert_to_mp4(input_path):
    output_path = input_path + "_converted.mp4"

    command = [
        FFMPEG_PATH,
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        output_path
    ]

    subprocess.run(command)
    return output_path if os.path.exists(output_path) else input_path

# LLaMA 
def generate_llava_report(item_class, location):
    prompt = f"""
You are an AI surveillance assistant.

An unattended object has been detected.

Details:
- Item: {item_class}
- Location: {location}

Generate a professional alert in the following format:

1. Title (max 6 words)
2. Summary (one sentence)
3. Action (recommended response)

Keep it concise and formal.
"""
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response['message']['content'].strip()
    except:
        return f"""Title: Unattended Item Alert
Summary: A {item_class} was detected unattended in {location}.
Action: Please verify and secure the item immediately."""

# DETECTION FUNCTION
def run_detection(video_path):

    cap = cv2.VideoCapture(video_path)

    item_timers = {}
    detected_set = set()

    detected_images = []
    reports = []

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress_bar = st.progress(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        progress_bar.progress(min(frame_count / total_frames, 1.0))

        results = yolo(frame, conf=0.25, verbose=False)

        person_present = False
        best_item = None
        best_conf = 0

        # Pick best detection only
        for box in results[0].boxes:
            class_name = yolo.names[int(box.cls[0])]
            confidence = float(box.conf[0])

            if class_name == PERSON_CLASS:
                person_present = True

            elif class_name in ITEM_CLASSES:
                mapped_class = CLASS_MAP[class_name]

                if confidence > best_conf:
                    best_conf = confidence
                    best_item = mapped_class

        detected_items = []
        if best_item:
            detected_items.append((best_item, best_conf))

        # LOGIC

        if person_present:
            item_timers.clear()
            continue

        for item, confidence in detected_items:

            if item in detected_set:
                continue

            if item not in item_timers:
                item_timers[item] = time.time()

            time_elapsed = time.time() - item_timers[item]

            if time_elapsed > DECISION_THRESHOLD_SECONDS:

                mlp_input = pd.DataFrame(
                    [[0, 1, confidence, time_elapsed]],
                    columns=['person_present', 'item_present', 'item_confidence', 'time_elapsed']
                )

                prediction = mlp.predict(mlp_input)[0]

                if prediction == 1 or confidence > 0.4:

                    detected_set.add(item)

                    ts = datetime.now()

                    img_filename = f"{item}_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"
                    img_path = os.path.join(IMAGE_LOG_DIR, img_filename)

                    cv2.imwrite(img_path, frame)

                    detected_images.append(img_path)

                    file_exists = os.path.exists(LOG_FILE)
                    with open(LOG_FILE, 'a', newline='') as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(['Timestamp', 'Item', 'Location', 'Image_File'])
                        writer.writerow([
                            ts.strftime("%Y-%m-%d %H:%M:%S"),
                            item,
                            CAMERA_LOCATION,
                            img_filename
                        ])

                    report = generate_llava_report(item, CAMERA_LOCATION)
                    reports.append(report)

    cap.release()
    progress_bar.empty()

    return detected_images, reports

# UI
st.title("Intelligent Lost Item Detection System")

uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi"])

if uploaded_file is not None:
    st.success("Video uploaded successfully!")

    suffix = "." + uploaded_file.name.split('.')[-1]
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    preview_path = convert_to_mp4(video_path)

    if os.path.exists(preview_path):
        with open(preview_path, "rb") as f:
            st.video(f.read())

    if st.button("Run Detection"):

        with st.spinner("Processing video... "):
            images, reports = run_detection(video_path)

        if images:
            st.success(f"{len(images)} unattended items detected!")

            for i in range(len(images)):
                st.image(images[i], caption=f"Detection {i+1}")
                st.write(reports[i])
                st.divider()

            #  TABLE VIEW
            if os.path.exists(LOG_FILE):
                df = pd.read_csv(LOG_FILE)

                st.subheader("Incident Summary Table")
                st.dataframe(df.tail(10))

        else:
            st.warning(" No unattended item detected.")