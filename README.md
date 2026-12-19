# 🚗 Driver Drowsiness Detection System

An AI-powered, real-time driver monitoring system that detects signs of fatigue using computer vision and deep learning. The application analyzes eye movements and closure patterns through a webcam to identify potential drowsiness and trigger timely alerts, helping improve road safety.

## 🎯 Objective

To develop an intelligent driver monitoring system that identifies early signs of drowsiness and provides immediate alerts, reducing the risk of fatigue-related road accidents.

## ✨ Features

- **Real-Time Face & Eye Detection:** Detects facial landmarks and tracks eye regions using MediaPipe and OpenCV.
- **CNN-Based Eye Classification:** Uses a trained deep learning model to classify eye states as Open or Closed.
- **Drowsiness Detection:** Analyzes consecutive eye-closure patterns to distinguish normal blinking from prolonged closure.
- **Instant Alerts:** Triggers alerts when potential drowsiness is detected.
- **Image-Based Testing:** Supports image uploads for testing eye-state predictions.
- **Interactive Interface:** Provides a simple interface for real-time monitoring and model testing.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Computer Vision | OpenCV, MediaPipe |
| Deep Learning | TensorFlow / Keras, CNN |
| Data Processing | NumPy |
| Visualization | Matplotlib |
| Tools | VS Code, Git, GitHub |

## ⚙️ How It Works

1. **Video Capture:** Captures live video frames through the webcam.
2. **Face Detection:** Uses MediaPipe FaceMesh to detect facial landmarks.
3. **Eye Region Extraction:** Identifies and extracts eye regions for analysis.
4. **Image Preprocessing:** Converts, resizes, and normalizes eye images to match the model's input requirements.
5. **Eye-State Classification:** Passes the processed eye images through the trained CNN to predict whether the eyes are Open or Closed.
6. **Drowsiness Analysis:** Tracks eye closure across consecutive frames and evaluates eye-related indicators to identify potential fatigue.
7. **Alert Generation:** Triggers an alert when prolonged eye closure indicates possible drowsiness.

## 📊 Results

- Achieved **97.08% classification accuracy** on the trained CNN model.
- Successfully integrated real-time face and eye tracking with deep learning-based classification.
- Implemented consecutive-frame analysis to improve drowsiness detection reliability.
- Supports both live webcam monitoring and image-based testing.

## 🚀 Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/Muskan-2725/DRIVER_DROWSINESS_PROJECT.git
cd DRIVER_DROWSINESS_PROJECT
```

**2. Create and activate a virtual environment (recommended)**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python app.py
```

## 🔮 Future Enhancements

- Integrate yawning detection and mouth movement analysis.
- Incorporate head-pose estimation for improved fatigue monitoring.
- Optimize the model for lightweight deployment on embedded devices.
- Explore infrared camera support for low-light environments.

## 📂 Repository

[**DRIVER_DROWSINESS_PROJECT**](https://github.com/Muskan-2725/DRIVER_DROWSINESS_PROJECT)

