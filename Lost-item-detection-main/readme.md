# Intelligent Lost & Found System

This is a smart surveillance project for our college that uses a hybrid AI pipeline (YOLOv8, MLP, LLaVA) to detect, classify, and report unattended items in classrooms.

## 🧠 Architecture

This system uses a three-stage pipeline that separates tasks for efficiency:

1.  **Stage 1: Latest Feature Extractor (YOLOv8)**
    * **Model:** Pre-trained YOLOv8.
    * **Function:** This state-of-the-art CNN acts as the "eyes." It performs all feature extraction and object detection in one step, identifying `person` and `suitcase` with high accuracy.

2.  **Stage 2: Traditional Classifier (MLP)**
    * **Model:** A custom-trained Multi-Layer Perceptron (ANN).
    * **Function:** This is the "decision-making brain." It receives the reliable features from YOLO (e.g., `person_present`, `item_confidence`) and combines them with a temporal feature (`time_elapsed`). It is trained on our custom dataset to make a nuanced decision on whether an item is truly "lost."

3.  **Stage 3: Contextual Reporting (LLaVA)**
    * **Model:** Pre-trained LLaVA (Large Language and Vision Assistant).
    * **Function:** This is the "voice." After the MLP confirms an alert, LLaVA analyzes a snapshot of the incident and—guided by a specific prompt—generates a helpful, contextual report for the college office.

## 🚀 How to Run This Project

### 1. Prerequisites

* **Ollama:** Make sure the [Ollama](https://ollama.com/) application is installed and running on your machine.
* **LLaVA Model:** Pull the LLaVA model by running:
    ```bash
    ollama pull llava
    ```
* **Test Video:** This repository does not include the large `video10.avi` file. You must add this video file to the main project folder locally.

### 2. Setup

1.  **Clone this repository:**
    ```bash
    git clone [https://github.com/Sowbharaniha/Lost-item-detection.git](https://github.com/Sowbharaniha/Lost-item-detection.git)
    cd Lost-item-detection
    ```
2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

### 3. Run the System

1.  **Train the MLP:**
    First, you must train the MLP model. This will read the `data.csv` and create the `mlp.pkl` file.
    ```bash
    python mlp.ipynb
    ```

2.  **Run the Main Application:**
    Once the model is trained, you can run the main detector.
    ```bash
    python final_detector_app.py
    ```

## 📂 Key Files

* `final_detector_app.py`: The main application that runs the full pipeline.
* `mlp.py`: The script to train the MLP model.
* `data.csv`: The 30-row dataset used for training the MLP.
* `requirements.txt`: A list of all necessary Python libraries.
