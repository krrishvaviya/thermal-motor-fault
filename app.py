
import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import FaultDetector, find_hotspot, zone_name


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Motor Fault Detection",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ AI-Based Induction Motor Fault Detection")
st.caption(
    "Thermal image analysis using ResNet18, Grad-CAM and "
    "relative hotspot detection"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_detector():
    return FaultDetector()


try:
    detector = load_detector()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def classify_frame(frame):
    """Classify a BGR image using the trained ResNet18 model."""

    label, confidence = detector.classify(frame)

    return {
        "label": label,
        "confidence": confidence,
        "fault": label.lower() != "healthy"
    }


def get_hotspot_info(frame):
    """Find a bright image region. This is not a temperature measurement."""

    spot = find_hotspot(frame)

    if spot is None:
        return None

    zone = zone_name(spot["motor"], spot["hot"])

    return {
        "zone": zone,
        "relative_intensity": spot["peak"],
        "spot": spot
    }


def draw_analysis(frame, prediction, hotspot):
    """Draw model prediction and image-region information."""

    output = frame.copy()

    if prediction["fault"]:
        color = (0, 0, 255)
    else:
        color = (0, 200, 0)

    cv2.putText(
        output,
        f"{prediction['label'].upper()} "
        f"{prediction['confidence']:.1%}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    if hotspot:
        spot = hotspot["spot"]

        x, y, w, h = spot["motor"]
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1
        )

        x, y, w, h = spot["hot"]
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        cv2.putText(
            output,
            f"Bright region: {hotspot['zone']}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )

    return output


def show_prediction(prediction):
    """Display classification result."""

    label = prediction["label"].capitalize()
    confidence = prediction["confidence"]

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Prediction", label)
    col2.metric("Model Confidence", f"{confidence:.2%}")
    col3.metric(
        "Classification",
        "Fault detected" if prediction["fault"] else "Healthy"
    )

    if prediction["fault"]:
        st.error(
            "The model classified this image as CORRODED bearing."
        )
    else:
        st.success(
            "The model classified this image as HEALTHY."
        )

    st.caption(
        "Confidence is the model's softmax score, not a calibrated "
        "probability of real-world correctness."
    )


def make_csv_download(dataframe, filename):
    csv_data = dataframe.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV Report",
        data=csv_data,
        file_name=filename,
        mime="text/csv"
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Project Controls")

mode = st.sidebar.radio(
    "Select Input",
    [
        "Upload Thermal Image",
        "Upload Thermal Video"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Video Analysis")

sample_seconds = st.sidebar.slider(
    "Analyse one frame every (seconds)",
    min_value=0.2,
    max_value=5.0,
    value=1.0,
    step=0.2
)

st.sidebar.divider()

st.sidebar.info(
    "The application currently analyses existing thermal images "
    "and videos. Live thermal camera integration will be added later."
)


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

if mode == "Upload Thermal Image":

    st.header("Thermal Image Analysis")

    uploaded_image = st.file_uploader(
        "Upload a motor thermal image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_image:

        image_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            np.uint8
        )

        frame = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            st.error("Could not read this image.")
            st.stop()

        st.subheader("Original Thermal Image")
        st.image(
            frame,
            channels="BGR",
            use_container_width=True
        )

        with st.spinner("Analysing image using ResNet18..."):

            prediction = classify_frame(frame)
            hotspot = get_hotspot_info(frame)

        st.divider()

        st.header("AI Detection Result")
        show_prediction(prediction)

        st.divider()

        st.header("Detection Visualization")

        annotated = draw_analysis(
            frame,
            prediction,
            hotspot
        )

        st.image(
            annotated,
            channels="BGR",
            caption="Model prediction and relative bright-region detection",
            use_container_width=True
        )

        if hotspot:

            st.subheader("Relative Hotspot Analysis")

            c1, c2 = st.columns(2)

            c1.metric(
                "Brightest Region Intensity",
                f"{hotspot['relative_intensity']}/255"
            )

            c2.metric(
                "Image Region",
                hotspot["zone"]
            )

            st.caption(
                "Intensity is based on the uploaded image's grayscale "
                "pixel values. It is not a physical temperature or proof "
                "that the bearing is located in this region."
            )

        else:
            st.warning(
                "No distinct bright region was identified by the "
                "image-based hotspot algorithm."
            )

        st.divider()

        st.header("Grad-CAM Explainability")

        with st.spinner("Generating Grad-CAM explanation..."):

            gradcam = detector.generate_gradcam(frame)

        g1, g2 = st.columns(2)

        with g1:
            st.subheader("Grad-CAM Heatmap")
            st.image(
                gradcam["heatmap"],
                channels="BGR",
                use_container_width=True
            )

        with g2:
            st.subheader("Grad-CAM Overlay")
            st.image(
                gradcam["overlay"],
                channels="BGR",
                use_container_width=True
            )

        st.caption(
            "Grad-CAM highlights image regions that influenced the "
            "model's prediction. It does not prove that a highlighted "
            "region caused the fault."
        )

        report = pd.DataFrame([{
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "File": uploaded_image.name,
            "Prediction": prediction["label"],
            "Confidence": round(prediction["confidence"], 5),
            "Fault_Detected": prediction["fault"],
            "Bright_Region": hotspot["zone"] if hotspot else "Not found",
            "Relative_Intensity": (
                hotspot["relative_intensity"] if hotspot else None
            )
        }])

        st.divider()
        st.header("Analysis Report")
        st.dataframe(report, use_container_width=True)

        make_csv_download(
            report,
            "motor_image_analysis.csv"
        )


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

elif mode == "Upload Thermal Video":

    st.header("Thermal Video Analysis")

    uploaded_video = st.file_uploader(
        "Upload a motor thermal video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:

        video_bytes = uploaded_video.getvalue()

        st.subheader("Uploaded Video")
        st.video(video_bytes)

        suffix = os.path.splitext(uploaded_video.name)[1]

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(video_bytes)
                temp_path = temp_file.name

            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():
                st.error("Could not open the uploaded video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:
                fps = 25.0

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            duration = (
                total_frames / fps if total_frames > 0 else 0
            )

            st.write(f"**Video FPS:** {fps:.2f}")
            st.write(f"**Video duration:** {duration:.2f} seconds")
            st.write(f"**Total frames:** {total_frames}")

            frame_interval = max(
                1,
                int(fps * sample_seconds)
            )

            st.info(
                f"The application will analyse approximately one frame "
                f"every {sample_seconds:.1f} seconds."
            )

            progress = st.progress(0)
            status = st.empty()
            preview = st.empty()

            results = []

            frame_index = 0
            analysed_count = 0
            fault_count = 0

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_index % frame_interval == 0:

                    timestamp = frame_index / fps

                    prediction = classify_frame(frame)
                    hotspot = get_hotspot_info(frame)

                    if prediction["fault"]:
                        fault_count += 1

                    results.append({
                        "Frame": frame_index,
                        "Time_seconds": round(timestamp, 2),
                        "Prediction": prediction["label"],
                        "Confidence": round(
                            prediction["confidence"], 5
                        ),
                        "Fault_Detected": prediction["fault"],
                        "Bright_Region": (
                            hotspot["zone"] if hotspot else "Not found"
                        ),
                        "Relative_Intensity": (
                            hotspot["relative_intensity"]
                            if hotspot else None
                        )
                    })

                    annotated = draw_analysis(
                        frame,
                        prediction,
                        hotspot
                    )

                    preview.image(
                        annotated,
                        channels="BGR",
                        caption=f"Analysed frame at {timestamp:.2f} seconds",
                        use_container_width=True
                    )

                    analysed_count += 1

                    status.write(
                        f"Analysed frames: {analysed_count} | "
                        f"Fault predictions: {fault_count}"
                    )

                frame_index += 1

                if total_frames > 0:
                    progress.progress(
                        min(frame_index / total_frames, 1.0)
                    )

            cap.release()

            progress.progress(1.0)
            status.success("Video analysis completed.")

            if not results:
                st.warning("No frames could be analysed.")
                st.stop()

            results_df = pd.DataFrame(results)

            st.divider()
            st.header("Video Analysis Summary")

            total_analysed = len(results_df)
            healthy_count = int(
                (results_df["Prediction"] == "healthy").sum()
            )
            corroded_count = int(
                (results_df["Prediction"] == "corroded").sum()
            )

            a, b, c, d = st.columns(4)

            a.metric("Frames Analysed", total_analysed)
            b.metric("Healthy Predictions", healthy_count)
            c.metric("Corroded Predictions", corroded_count)
            d.metric(
                "Fault Prediction Rate",
                f"{corroded_count / total_analysed:.1%}"
            )

            st.subheader("Prediction Distribution")

            distribution = pd.DataFrame({
                "Class": ["Healthy", "Corroded"],
                "Frames": [healthy_count, corroded_count]
            })

            st.bar_chart(
                distribution.set_index("Class")
            )

            st.subheader("Frame-by-Frame Results")

            st.dataframe(
                results_df,
                use_container_width=True
            )

            st.subheader("Prediction Timeline")

            timeline = results_df[
                ["Time_seconds", "Confidence"]
            ].set_index("Time_seconds")

            st.line_chart(timeline)

            make_csv_download(
                results_df,
                "motor_video_analysis.csv"
            )

            st.caption(
                "Video fault prediction rate is the proportion of sampled "
                "frames classified as corroded. It is not a measured "
                "motor failure probability or a diagnosis."
            )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Final-year BTech AI & Data Science project | "
    "ResNet18-based induction motor thermal image classification"
)
