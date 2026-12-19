from pathlib import Path
import threading

import av
import cv2
import joblib
import mediapipe as mp
import streamlit as st

from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

MODEL_FILE = Path("models/sign_language_model.joblib")

st.set_page_config(
    page_title="AI Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

st.title("AI-Based Sign Language Recognition System")
st.write("Show your trained hand signs to the webcam.")

if not MODEL_FILE.exists():
    st.error("Model not found. Collect data and train first.")
    st.stop()

model = joblib.load(MODEL_FILE)["model"]


class SignProcessor(VideoProcessorBase):

    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.lock = threading.Lock()
        self.prediction = "Show your hand"
        self.confidence = 0.0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        label = "No hand detected"
        confidence = 0.0

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            mp.solutions.drawing_utils.draw_landmarks(
                image,
                hand,
                mp.solutions.hands.HAND_CONNECTIONS
            )

            values = []

            for point in hand.landmark:
                values.extend([point.x, point.y, point.z])

            label = str(model.predict([values])[0])
            confidence = float(max(model.predict_proba([values])[0]))

            cv2.putText(
                image,
                f"{label} ({confidence * 100:.1f}%)",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        with self.lock:
            self.prediction = label
            self.confidence = confidence

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


st.info("Click START and allow webcam access.")

ctx = webrtc_streamer(
    key="sign-language",
    video_processor_factory=SignProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if ctx.video_processor:
    with ctx.video_processor.lock:
        prediction = ctx.video_processor.prediction
        confidence = ctx.video_processor.confidence

    st.subheader("Prediction: " + prediction)

    if confidence:
        st.write(f"Confidence: {confidence * 100:.1f}%")
