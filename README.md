# Intelligent Lost Item Detection System

## Overview

This project presents an AI-based intelligent system for detecting unattended objects in video footage. The system integrates computer vision, machine learning, and generative AI to identify lost items such as bags and laptops, analyze their context, and generate structured alerts. It is designed for automated surveillance in environments such as classrooms, offices, and public spaces.

---

## Features

- Object detection using YOLOv8  
- Time-based unattended object detection  
- Decision-making using a Multi-Layer Perceptron (MLP)  
- Duplicate detection prevention  
- AI-generated alerts using LLaMA3  
- Video format conversion using FFmpeg  
- Interactive user interface using Streamlit  
- Incident logging and tabular visualization  

---

## System Architecture

The system follows a modular pipeline:

1. Video Input  
2. Frame Extraction using OpenCV  
3. Object Detection using YOLOv8  
4. Temporal Analysis (10-second threshold)  
5. Feature Extraction  
6. Classification using MLP  
7. Alert Generation using LLaMA3  
8. Logging and Visualization in Streamlit  

---

## Technologies Used

- Python  
- YOLOv8 (Ultralytics)  
- Scikit-learn (MLP Classifier)  
- OpenCV  
- Streamlit  
- Ollama (LLaMA3)  
- FFmpeg  
- Pandas  

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
