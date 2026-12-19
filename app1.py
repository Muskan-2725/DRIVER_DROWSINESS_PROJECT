import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision import transforms
import cv2 as cv
import numpy as np
from PIL import Image
import mediapipe as mp

from eye_detect import calculate_ear
from mouth_mar import calculate_mar
from face_direction import get_face_direction


# PAGE CONFIG

st.set_page_config(page_title="Drowsiness Detection", layout="wide")
st.title("🚗 Driver Drowsiness Detection System")


# DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LOAD MODEL 

model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

model.classifier = nn.Sequential(
    nn.Linear(1280, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(256, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(0.3),

    nn.Linear(64, 1)
)

model.load_state_dict(torch.load("drowsiness_mobilenet.pth", map_location=device))
model = model.to(device)
model.eval()


# TRANSFORM 
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# MEDIAPIPE

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

LEFT_EYE_IDX  = [33, 133, 160, 159, 158, 144, 153, 154]
RIGHT_EYE_IDX = [362, 263, 387, 386, 385, 373, 380, 381]


# EYE CROPPING 
def crop_eye(indices, landmarks, frame):
    h, w, _ = frame.shape
    pts = [(int(landmarks.landmark[i].x * w),
            int(landmarks.landmark[i].y * h)) for i in indices]

    x_vals = [p[0] for p in pts]
    y_vals = [p[1] for p in pts]

    eye_w  = max(x_vals) - min(x_vals)
    eye_h  = max(y_vals) - min(y_vals)
    margin = max(15, int(0.4 * max(eye_w, eye_h)))

    x_min = max(min(x_vals) - margin, 0)
    x_max = min(max(x_vals) + margin, w)
    y_min = max(min(y_vals) - margin, 0)
    y_max = min(max(y_vals) + margin, h)

    return frame[y_min:y_max, x_min:x_max]

# PREDICTION
# prob > 0.5 = OPEN (awake)
# prob < 0.5 = CLOSED (drowsy)

def predict_eye(img, is_bgr=True):
    if is_bgr:
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    img    = Image.fromarray(img)
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        prob   = torch.sigmoid(output).item()

    return prob

# ==============================
# SIDEBAR
# ==============================
mode  = st.sidebar.radio("Select Mode", ["Webcam", "Upload Image"])
THRESH = 0.5

# ==========================================================
# ===================== WEBCAM MODE ========================
# ==========================================================
if mode == "Webcam":

    run          = st.checkbox("Start Webcam")
    frame_window = st.image([])
    status_text  = st.empty()

    if run:
        cap = cv.VideoCapture(0)

        calibrated       = False
        frame_count      = 0
        calib_ear_values = []
        calib_mar_values = []
        baseline_ear     = 0
        baseline_mar     = 0

        sleep_counter      = 0
        yawn_counter       = 0
        eye_closed_counter = 0
        EYE_CLOSED_FRAMES  = 3

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame   = cv.resize(frame, (640, 480))
            rgb     = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]

                direction = get_face_direction(face_landmarks, frame)
                ear, _    = calculate_ear(face_landmarks, frame)
                mar, _    = calculate_mar(face_landmarks, frame)

                left_eye  = crop_eye(LEFT_EYE_IDX,  face_landmarks, frame)
                right_eye = crop_eye(RIGHT_EYE_IDX, face_landmarks, frame)

                if left_eye.size != 0 and right_eye.size != 0:
                    prob_left  = predict_eye(left_eye,  is_bgr=True)
                    prob_right = predict_eye(right_eye, is_bgr=True)

                    # min = both eyes must be closed
                    open_score = min(prob_left, prob_right)

                    # gradual decay instead of hard reset
                    if open_score < THRESH:
                        eye_closed_counter += 1
                    else:
                        eye_closed_counter = max(0, eye_closed_counter - 1)

                # ---------------- CALIBRATION ----------------
                if not calibrated:
                    calib_ear_values.append(ear)
                    calib_mar_values.append(mar)
                    frame_count += 1
                    status_text.warning(f"Calibrating... {frame_count}/40")

                    if frame_count == 40:
                        baseline_ear = max(calib_ear_values)
                        baseline_mar = min(calib_mar_values)
                        calibrated   = True

                    frame_window.image(rgb)
                    continue

                EAR_THRESHOLD = baseline_ear * 0.80
                MAR_THRESHOLD = max(0.50, baseline_mar + 0.15)

                if direction == "FORWARD":

                    # model OR EAR with counter gate
                    if (eye_closed_counter >= EYE_CLOSED_FRAMES and
                            (open_score < THRESH or ear < EAR_THRESHOLD)):
                        sleep_counter += 1
                    else:
                        sleep_counter = max(0, sleep_counter - 1)

                    if mar > MAR_THRESHOLD:
                        yawn_counter += 1
                    else:
                        yawn_counter = max(0, yawn_counter - 1)

                else:
                    sleep_counter = max(0, sleep_counter - 1)
                    yawn_counter  = max(0, yawn_counter  - 1)
                    cv.putText(frame, "LOOK STRAIGHT!", (50, 100),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if sleep_counter > 8:
                    status_text.error("😴 DROWSY")
                    cv.putText(frame, "DROWSY!", (50, 100),
                               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                elif yawn_counter > 4:
                    status_text.warning("😮 YAWNING")
                    cv.putText(frame, "YAWNING!", (50, 100),
                               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)

                else:
                    status_text.success("👀 AWAKE")

            else:
                status_text.warning("No face detected")

            frame_window.image(cv.cvtColor(frame, cv.COLOR_BGR2RGB))

        cap.release()


# ==========================================================
# ===================== UPLOAD MODE ========================
# ==========================================================
if mode == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload Face Image",
        type=["jpg", "png", "jpeg", "webp", "avif"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        frame = np.array(image)

        st.image(frame, caption="Uploaded Image", use_column_width=True)

        results = face_mesh.process(frame)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]

            left_eye  = crop_eye(LEFT_EYE_IDX,  landmarks, frame)
            right_eye = crop_eye(RIGHT_EYE_IDX, landmarks, frame)

            if left_eye.size != 0 and right_eye.size != 0:

                prob_left  = predict_eye(left_eye,  is_bgr=False)
                prob_right = predict_eye(right_eye, is_bgr=False)

                st.write(f"Left eye prob (open): `{prob_left:.2f}` | Right eye prob (open): `{prob_right:.2f}`")

                # min = both must be open for AWAKE
                open_score = min(prob_left, prob_right)

                # high prob = open = AWAKE
                if open_score >= THRESH:
                    st.success(f"👀 AWAKE — both eyes open (confidence: {open_score:.2f})")
                else:
                    st.error(f"😴 DROWSY — eye(s) closed (confidence: {1 - open_score:.2f})")

                col1, col2 = st.columns(2)
                with col1:
                    st.image(left_eye,  caption=f"Left Eye  ({prob_left:.2f})",  width=150)
                with col2:
                    st.image(right_eye, caption=f"Right Eye ({prob_right:.2f})", width=150)

            else:
                st.warning("Eyes not detected properly")

        else:
            st.error("No face detected in image")