
import os
import tempfile
import math
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import FaultDetector, find_hotspot, zone_name
from knowledge import get_info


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
    """Classify a BGR image using ResNet18."""

    label, confidence = detector.classify(frame)

    label = label.lower()

    return {
        "label": label,
        "confidence": confidence,
        "fault": label != "healthy"
    }


def smooth_prediction(prediction_history, current_prediction):
    """Smooth predictions using majority voting."""

    prediction_history.append(
        current_prediction["label"].lower()
    )

    counts = {
        "healthy": prediction_history.count("healthy"),
        "corroded": prediction_history.count("corroded")
    }

    if counts["healthy"] == counts["corroded"]:
        stable_label = current_prediction["label"].lower()
    else:
        stable_label = max(counts, key=counts.get)

    return {
        "label": stable_label,
        "fault": stable_label != "healthy",
        "votes_healthy": counts["healthy"],
        "votes_corroded": counts["corroded"],
        "window_size": len(prediction_history)
    }


def get_fault_status(smoothed_prediction, smoothing_window):
    """Require 80% agreement in a complete prediction window."""

    healthy_votes = smoothed_prediction["votes_healthy"]
    corroded_votes = smoothed_prediction["votes_corroded"]
    current_window = smoothed_prediction["window_size"]

    if current_window < smoothing_window:
        return "Uncertain"

    required_votes = math.ceil(smoothing_window * 0.8)

    if corroded_votes >= required_votes:
        return "Suspected Fault"

    if healthy_votes >= required_votes:
        return "No Fault Detected"

    return "Uncertain"


def get_hotspot_info(frame):
    """Find a bright image region, not a temperature measurement."""

    spot = find_hotspot(frame)

    if spot is None:
        return None

    zone = zone_name(
        spot["motor"],
        spot["hot"]
    )

    return {
        "zone": zone,
        "relative_intensity": spot["peak"],
        "spot": spot
    }


def draw_analysis(
    frame,
    prediction,
    hotspot,
    stable_prediction=None,
    fault_status=None
):
    """Draw AI prediction, stable prediction and fault status."""

    output = frame.copy()

    color = (
        (0, 0, 255)
        if prediction["fault"]
        else (0, 200, 0)
    )

    cv2.putText(
        output,
        f"AI: {prediction['label'].upper()} "
        f"{prediction['confidence']:.1%}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    if stable_prediction is not None:

        stable_color = (
            (0, 0, 255)
            if stable_prediction["fault"]
            else (0, 200, 0)
        )

        cv2.putText(
            output,
            f"STABLE: {stable_prediction['label'].upper()}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            stable_color,
            2
        )

    if fault_status:

        if fault_status == "Suspected Fault":
            status_color = (0, 0, 255)

        elif fault_status == "No Fault Detected":
            status_color = (0, 200, 0)

        else:
            status_color = (0, 200, 255)

        cv2.putText(
            output,
            f"STATUS: {fault_status.upper()}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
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
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2
        )

    return output


def show_prediction(prediction):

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
            "The model classified this image as a "
            "CORRODED-bearing image."
        )
    else:
        st.success(
            "The model classified this image as HEALTHY."
        )

    st.caption(
        "Confidence is the model's softmax score, not a calibrated "
        "probability of real-world correctness."
    )


def display_info_section(title, value):

    if value is None:
        return

    if isinstance(value, str):

        if value.strip():
            st.subheader(title)
            st.write(value)

    elif isinstance(value, (list, tuple)):

        if value:
            st.subheader(title)

            for item in value:
                st.markdown(f"- {item}")

    else:
        st.subheader(title)
        st.write(value)


def get_first_available(info, possible_keys):

    for key in possible_keys:

        if key in info and info[key] is not None:
            return info[key]

    return None


# --------------------------------------------------
# SINGLE IMAGE DIAGNOSIS
# --------------------------------------------------

def show_diagnosis(prediction, hotspot):

    label = prediction["label"].lower()

    zone = (
        hotspot["zone"]
        if hotspot
        else "Not identified"
    )

    info = get_info(
        issue=None,
        label=label,
        zone=zone
    )

    st.divider()
    st.header("Fault Diagnosis and Maintenance Guidance")

    if label == "corroded":

        st.error(
            "Possible corroded-bearing fault detected"
        )

        st.write(
            "The trained AI model classified the uploaded image "
            "as belonging to the corroded-bearing class."
        )

        st.warning(
            "This is a model-based suspicion, not physical confirmation "
            "of bearing corrosion. A technician must verify the fault."
        )

    elif label == "healthy":

        st.success(
            "No corroded-bearing fault detected"
        )

        st.write(
            "The model classified this image as healthy. "
            "This does not guarantee that every motor component "
            "is free from faults."
        )

    else:

        st.warning(
            f"Unrecognized model classification: {label}"
        )

    title = get_first_available(
        info,
        ["title", "diagnosis", "name"]
    )

    if title:
        st.subheader(title)

    component = get_first_available(
        info,
        ["component", "suspected_component", "area"]
    )

    if component:
        st.write(f"**Component information:** {component}")

    st.caption(
        "The current model classifies healthy versus corroded-bearing "
        "images. It does not independently locate a damaged physical part."
    )

    if hotspot:

        st.write(
            f"**Approximate bright image region:** {zone}"
        )

        st.write(
            f"**Relative image intensity:** "
            f"{hotspot['relative_intensity']}/255"
        )

        st.caption(
            "This is a grayscale image intensity, not a physical "
            "temperature or confirmed bearing location."
        )

    causes = get_first_available(
        info,
        ["causes", "possible_causes", "reasons"]
    )

    display_info_section("Possible Causes", causes)

    actions = get_first_available(
        info,
        [
            "actions",
            "recommendations",
            "recommended_actions",
            "maintenance"
        ]
    )

    display_info_section(
        "Recommended Maintenance Actions",
        actions
    )

    outlook = get_first_available(
        info,
        [
            "outlook",
            "consequences",
            "possible_consequences",
            "risk"
        ]
    )

    display_info_section(
        "Possible Consequences",
        outlook
    )

    st.warning(
        "Safety precaution: Isolate and lock out the motor before "
        "touching or opening it. Inspection and repair should be "
        "performed by a qualified technician."
    )


# --------------------------------------------------
# VIDEO FAULT STATUS
# --------------------------------------------------

def show_fault_status(status):

    st.subheader("Latest Window Fault Status")

    if status == "Suspected Fault":

        st.error(
            "🔴 SUSPECTED FAULT — The selected prediction window "
            "has sufficient corroded votes."
        )

    elif status == "No Fault Detected":

        st.success(
            "🟢 NO FAULT DETECTED — The selected prediction window "
            "has sufficient healthy votes."
        )

    else:

        st.warning(
            "🟡 UNCERTAIN — The prediction window does not yet "
            "have sufficient agreement."
        )

    st.caption(
        "This is the result for the latest prediction window. "
        "It is separate from the overall video diagnosis."
    )


# --------------------------------------------------
# VIDEO-LEVEL FAULT DIAGNOSIS
# --------------------------------------------------

def show_video_diagnosis(results_df):

    suspected_count = int(
        (results_df["Fault_Status"] == "Suspected Fault").sum()
    )

    no_fault_count = int(
        (results_df["Fault_Status"] == "No Fault Detected").sum()
    )

    uncertain_count = int(
        (results_df["Fault_Status"] == "Uncertain").sum()
    )

    st.divider()
    st.header("🔧 Fault Causes & Recommended Solutions")

    counts = {
        "Suspected Fault": suspected_count,
        "No Fault Detected": no_fault_count,
        "Uncertain": uncertain_count
    }

    highest_count = max(counts.values())

    winners = [
        name for name, count in counts.items()
        if count == highest_count
    ]

    overall_status = (
        winners[0]
        if len(winners) == 1
        else "Uncertain"
    )

    st.subheader("Overall Video Diagnosis")

    if overall_status == "Suspected Fault":

        st.error("🔴 OVERALL RESULT: SUSPECTED BEARING FAULT")

        st.write(
            f"{suspected_count} analysed frames were marked "
            "as suspected fault. A physical inspection is recommended."
        )

        st.caption(
            "This is a model-based suspicion, not confirmation "
            "of bearing corrosion."
        )

        info = get_info(
            issue=None,
            label="corroded",
            zone="Not identified"
        )

        st.divider()
        st.subheader("Possible Fault Identified")

        st.write(
            f"**{info.get('title', 'Possible bearing fault')}**"
        )

        st.info(
            "The model classifies healthy versus corroded-bearing "
            "images. It does not independently identify the exact "
            "physical cause or location of damage."
        )

        component = info.get("component")

        if component:
            st.write(f"**Component:** {component}")

        display_info_section(
            "Possible Causes",
            info.get("causes")
        )

        display_info_section(
            "Recommended Solutions / Maintenance Actions",
            info.get("actions")
        )

        display_info_section(
            "Possible Effects If Left Unchecked",
            info.get("outlook")
        )

    elif overall_status == "No Fault Detected":

        st.success("🟢 OVERALL RESULT: NO FAULT DETECTED")

        st.write(
            f"{no_fault_count} analysed frames were marked "
            "as No Fault Detected."
        )

        st.info(
            "The model did not find sufficient evidence of the "
            "corroded-bearing class in the overall video result. "
            "This does not guarantee that the motor is free of faults."
        )

        info = get_info(
            issue=None,
            label="healthy",
            zone="Not identified"
        )

        display_info_section(
            "Preventive Maintenance Recommendations",
            info.get("actions")
        )

        display_info_section(
            "Maintenance Outlook",
            info.get("outlook")
        )

    else:

        st.warning("🟡 OVERALL RESULT: UNCERTAIN")

        st.write(
            f"{uncertain_count} analysed frames were uncertain. "
            "The video does not provide sufficient agreement for "
            "a reliable overall decision."
        )

        st.info(
            "Recommended action: Record another thermal video under "
            "stable operating conditions and arrange a qualified "
            "physical inspection if abnormal symptoms are present."
        )

        if suspected_count > 0:

            st.subheader("Additional Model Observations")

            st.write(
                f"{suspected_count} sampled frames were marked "
                "as Suspected Fault."
            )

            st.caption(
                "These individual frame observations are not enough "
                "to establish an overall bearing-fault diagnosis."
            )

        if no_fault_count > 0:

            st.write(
                f"{no_fault_count} sampled frames were marked "
                "as No Fault Detected."
            )

    st.caption(
        "Overall diagnosis is based on the most frequent frame-status "
        "category. It is a screening result, not a confirmed "
        "motor-health diagnosis."
    )

    st.warning(
        "Safety precaution: Isolate and lock out the motor before "
        "physical inspection. Inspection and repair must be performed "
        "by a qualified technician."
    )


# --------------------------------------------------
# FAULT TIMESTAMPS AND OCCURRENCE ANALYSIS
# --------------------------------------------------

def show_fault_pattern_analysis(results_df):

    st.divider()
    st.header("📊 Fault Occurrence and Trend Analysis")

    total = len(results_df)

    if total == 0:
        st.warning("No analysed frames available for trend analysis.")
        return

    suspected = results_df[
        results_df["Fault_Status"] == "Suspected Fault"
    ].copy()

    suspected_count = len(suspected)

    occurrence_percentage = (
        suspected_count / total * 100
    )

    first_half = results_df.iloc[:max(1, total // 2)]
    second_half = results_df.iloc[total // 2:]

    first_half_count = int(
        (first_half["Fault_Status"] == "Suspected Fault").sum()
    )

    second_half_count = int(
        (second_half["Fault_Status"] == "Suspected Fault").sum()
    )

    if suspected_count == 0:

        trend = "No suspected fault detections"

        trend_description = (
            "No analysed frame met the suspected-fault decision rule."
        )

    elif second_half_count > first_half_count:

        trend = "Increasing detections"

        trend_description = (
            "More suspected fault frames occurred in the second half "
            "of the analysed video."
        )

    elif second_half_count < first_half_count:

        trend = "Decreasing detections"

        trend_description = (
            "Fewer suspected fault frames occurred in the second half "
            "of the analysed video."
        )

    elif suspected_count < total:

        trend = "Intermittent / Similar detections"

        trend_description = (
            "Suspected fault detections were distributed across the "
            "video without a clear increase or decrease."
        )

    else:

        trend = "Persistent detections"

        trend_description = (
            "Every analysed frame was marked as a suspected fault."
        )

    longest_run = 0
    current_run = 0

    for fault_status in results_df["Fault_Status"]:

        if fault_status == "Suspected Fault":

            current_run += 1
            longest_run = max(longest_run, current_run)

        else:

            current_run = 0

    # Project-defined inspection priority.
    # This is not a certified engineering risk score.

    if suspected_count == 0:

        priority = "Routine"

        priority_description = (
            "No sampled frames were marked as suspected fault. "
            "Continue normal preventive maintenance."
        )

    elif occurrence_percentage >= 30 or longest_run >= 3:

        priority = "High"

        priority_description = (
            "A relatively frequent or consecutive pattern of suspected "
            "detections was observed. Arrange a prompt physical inspection."
        )

    elif occurrence_percentage >= 10:

        priority = "Moderate"

        priority_description = (
            "Some sampled frames were marked as suspected fault. "
            "Arrange a maintenance inspection and review the motor's "
            "operating conditions."
        )

    else:

        priority = "Low"

        priority_description = (
            "A small proportion of sampled frames were marked as "
            "suspected fault. Continue monitoring and verify if the "
            "pattern repeats."
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Fault Occurrence",
        f"{occurrence_percentage:.1f}%"
    )

    c2.metric(
        "Suspected Frames",
        f"{suspected_count}/{total}"
    )

    c3.metric(
        "Longest Consecutive Run",
        longest_run
    )

    c4.metric(
        "Detection Trend",
        trend
    )

    st.caption(
        "Occurrence percentage = suspected fault frames divided by "
        "all analysed frames × 100. It is not the probability that "
        "the motor is faulty."
    )

    st.subheader("Detection Trend")

    if trend == "Increasing detections":

        st.warning(trend_description)

    elif trend == "Decreasing detections":

        st.info(trend_description)

    elif suspected_count == 0:

        st.success(trend_description)

    else:

        st.info(trend_description)

    st.write(
        f"**First half:** {first_half_count} suspected frames"
    )

    st.write(
        f"**Second half:** {second_half_count} suspected frames"
    )

    st.subheader("Maintenance Inspection Priority")

    if priority == "High":

        st.error(f"🔴 {priority} PRIORITY")

    elif priority == "Moderate":

        st.warning(f"🟡 {priority} PRIORITY")

    elif priority == "Low":

        st.info(f"🔵 {priority} PRIORITY")

    else:

        st.success(f"🟢 {priority} PRIORITY")

    st.write(priority_description)

    st.caption(
        "Priority is a project-defined screening indicator based on "
        "sampled detections. It is not a certified severity assessment. "
        "Physical inspection should determine actual urgency."
    )

    st.divider()
    st.subheader("⏱️ Suspected Fault Timestamps")

    if suspected_count > 0:

        timestamp_table = suspected[
            [
                "Frame",
                "Time_seconds",
                "Raw_Prediction",
                "Raw_Confidence",
                "Smoothed_Prediction",
                "Healthy_Votes",
                "Corroded_Votes",
                "Fault_Status"
            ]
        ].copy()

        timestamp_table["Time"] = timestamp_table[
            "Time_seconds"
        ].apply(
            lambda value: (
                f"{int(value // 60):02d}:"
                f"{value % 60:05.2f}"
            )
        )

        timestamp_table = timestamp_table[
            [
                "Frame",
                "Time",
                "Time_seconds",
                "Raw_Prediction",
                "Raw_Confidence",
                "Smoothed_Prediction",
                "Healthy_Votes",
                "Corroded_Votes",
                "Fault_Status"
            ]
        ]

        st.write(
            "The following timestamps identify sampled frames "
            "that met the suspected-fault decision rule."
        )

        st.dataframe(
            timestamp_table,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Fault Timestamp Report",
            data=timestamp_table.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="motor_fault_timestamps.csv",
            mime="text/csv"
        )

    else:

        st.success(
            "No analysed frame met the suspected-fault decision rule."
        )

    st.divider()
    st.subheader("Fault Detection Over Time")

    timeline = results_df[
        [
            "Time_seconds",
            "Fault_Status"
        ]
    ].copy()

    timeline["Suspected_Fault"] = (
        timeline["Fault_Status"] == "Suspected Fault"
    ).astype(int)

    timeline = timeline[
        [
            "Time_seconds",
            "Suspected_Fault"
        ]
    ].set_index("Time_seconds")

    st.line_chart(timeline)

    st.caption(
        "A value of 1 represents a suspected-fault frame; "
        "0 represents another status. This chart shows model decisions, "
        "not measured physical fault severity."
    )


# --------------------------------------------------
# CSV DOWNLOAD
# --------------------------------------------------

def make_csv_download(dataframe, filename):

    csv_data = dataframe.to_csv(
        index=False
    ).encode("utf-8")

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

smoothing_window = st.sidebar.selectbox(
    "Prediction smoothing window",
    options=[3, 5, 7],
    index=1
)

st.sidebar.caption(
    "A larger window generally produces steadier predictions "
    "but may delay a change in the displayed result."
)

st.sidebar.info(
    "Fault status requires at least 80% agreement in a complete "
    "prediction window. Incomplete windows are marked uncertain."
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

        show_diagnosis(
            prediction,
            hotspot
        )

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
            caption=(
                "Model prediction and relative bright-region detection"
            ),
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

        # --------------------------------------------------
        # GRAD-CAM EXPLAINABILITY
        # --------------------------------------------------

        st.divider()
        st.header("Grad-CAM Explainability")

        with st.spinner("Generating Grad-CAM explanation..."):

            gradcam = detector.generate_gradcam(frame)

        st.subheader("Visual Explanation")

        g1, g2 = st.columns(2)

        with g1:

            st.markdown("**Grad-CAM Heatmap**")

            st.image(
                gradcam["heatmap"],
                channels="BGR",
                use_container_width=True
            )

        with g2:

            st.markdown("**Grad-CAM Overlay**")

            st.image(
                gradcam["overlay"],
                channels="BGR",
                use_container_width=True
            )

        st.caption(
            "The heatmap represents image regions that contributed "
            "to the model's selected prediction. The overlay combines "
            "this attention visualization with the original image."
        )

        # --------------------------------------------------
        # ATTENTION MEASUREMENTS
        # --------------------------------------------------

        st.divider()
        st.subheader("Grad-CAM Attention Measurements")

        highlighted_area = gradcam.get(
            "highlighted_area_percentage"
        )

        attention_intensity = gradcam.get(
            "mean_attention_intensity"
        )

        attention_point = gradcam.get(
            "strongest_attention_point"
        )

        attention_box = gradcam.get(
            "attention_box"
        )

        m1, m2, m3 = st.columns(3)

        with m1:

            if highlighted_area is not None:

                st.metric(
                    "Highlighted Image Area",
                    f"{highlighted_area:.2f}%"
                )

            else:

                st.metric(
                    "Highlighted Image Area",
                    "Unavailable"
                )

        with m2:

            if attention_intensity is not None:

                st.metric(
                    "Mean Attention Intensity",
                    f"{attention_intensity:.2f}"
                )

            else:

                st.metric(
                    "Mean Attention Intensity",
                    "Unavailable"
                )

        with m3:

            if attention_point is not None:

                point_x, point_y = attention_point

                st.metric(
                    "Strongest Attention Point",
                    f"({point_x}, {point_y})"
                )

            else:

                st.metric(
                    "Strongest Attention Point",
                    "Unavailable"
                )

        # --------------------------------------------------
        # ATTENTION REGION DETAILS
        # --------------------------------------------------

        st.subheader("Attention Region Details")

        if attention_box is not None:

            box_x, box_y, box_w, box_h = attention_box

            a1, a2, a3, a4 = st.columns(4)

            a1.metric("X Coordinate", int(box_x))
            a2.metric("Y Coordinate", int(box_y))
            a3.metric("Region Width", int(box_w))
            a4.metric("Region Height", int(box_h))

            st.info(
                "The bounding box identifies a region of strong "
                "Grad-CAM activation in the image. It is an approximate "
                "visual attention region, not a verified physical "
                "component or fault location."
            )

        else:

            st.warning(
                "No distinct attention bounding box was identified."
            )

        # --------------------------------------------------
        # EVIDENCE INTERPRETATION
        # --------------------------------------------------

        st.divider()
        st.subheader("Evidence Interpretation")

        st.write(
            f"**Model prediction:** "
            f"{gradcam.get('label', prediction['label']).capitalize()}"
        )

        st.write(
            f"**Model confidence:** "
            f"{gradcam.get('confidence', prediction['confidence']):.2%}"
        )

        if highlighted_area is not None:

            st.write(
                f"**Highlighted image area:** "
                f"{highlighted_area:.2f}%"
            )

        else:

            st.write(
                "**Highlighted image area:** Unavailable"
            )

        if prediction["fault"]:

            st.warning(
                "The model classified this image as belonging to "
                "the corroded-bearing class. Grad-CAM provides visual "
                "evidence about which image regions influenced that "
                "classification. It does not independently establish "
                "bearing corrosion or identify its physical cause."
            )

        else:

            st.success(
                "The model classified this image as healthy. "
                "Grad-CAM shows which image regions influenced this "
                "classification. It does not guarantee that the motor "
                "is free from physical faults."
            )

        st.caption(
            "Important limitations: Grad-CAM attention is not a "
            "temperature measurement, fault-severity score, component "
            "detector, or proof of causation. The highlighted area "
            "percentage and mean attention intensity are visualization "
            "measurements, not engineering health indicators."
        )

        # --------------------------------------------------
        # IMAGE ANALYSIS REPORT
        # --------------------------------------------------

        report = pd.DataFrame([{

            "Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "File": uploaded_image.name,

            "Prediction": prediction["label"],

            "Confidence": round(
                prediction["confidence"],
                5
            ),

            "Fault_Detected": prediction["fault"],

            "Bright_Region": (
                hotspot["zone"] if hotspot else "Not found"
            ),

            "Relative_Intensity": (
                hotspot["relative_intensity"]
                if hotspot else None
            ),

            "GradCAM_Highlighted_Area_Percentage": (
                highlighted_area
            ),

            "GradCAM_Mean_Attention_Intensity": (
                attention_intensity
            ),

            "GradCAM_Strongest_Point_X": (
                attention_point[0]
                if attention_point is not None
                else None
            ),

            "GradCAM_Strongest_Point_Y": (
                attention_point[1]
                if attention_point is not None
                else None
            ),

            "GradCAM_Attention_Box": (
                str(attention_box)
                if attention_box is not None
                else "Not identified"
            )

        }])

        st.divider()
        st.header("Analysis Report")

        st.dataframe(
            report,
            use_container_width=True
        )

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

        suffix = os.path.splitext(
            uploaded_video.name
        )[1]

        temp_path = None
        cap = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(video_bytes)
                temp_path = temp_file.name

            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():

                st.error(
                    "Could not open the uploaded video."
                )

                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:
                fps = 25.0

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            duration = (
                total_frames / fps
                if total_frames > 0
                else 0
            )

            st.write(f"**Video FPS:** {fps:.2f}")

            st.write(
                f"**Video duration:** {duration:.2f} seconds"
            )

            st.write(
                f"**Total frames:** {total_frames}"
            )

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

            prediction_history = deque(
                maxlen=smoothing_window
            )

            frame_index = 0
            analysed_count = 0

            raw_fault_count = 0
            stable_fault_count = 0

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_index % frame_interval == 0:

                    timestamp = frame_index / fps

                    prediction = classify_frame(frame)

                    hotspot = get_hotspot_info(frame)

                    if prediction["fault"]:
                        raw_fault_count += 1

                    stable_prediction = smooth_prediction(
                        prediction_history,
                        prediction
                    )

                    if stable_prediction["fault"]:
                        stable_fault_count += 1

                    fault_status = get_fault_status(
                        stable_prediction,
                        smoothing_window
                    )

                    results.append({

                        "Frame": frame_index,

                        "Time_seconds": round(
                            timestamp,
                            2
                        ),

                        "Raw_Prediction": prediction["label"],

                        "Raw_Confidence": round(
                            prediction["confidence"],
                            5
                        ),

                        "Raw_Fault_Detected": prediction["fault"],

                        "Smoothed_Prediction": (
                            stable_prediction["label"]
                        ),

                        "Smoothed_Fault_Detected": (
                            stable_prediction["fault"]
                        ),

                        "Healthy_Votes": (
                            stable_prediction["votes_healthy"]
                        ),

                        "Corroded_Votes": (
                            stable_prediction["votes_corroded"]
                        ),

                        "Window_Size": (
                            stable_prediction["window_size"]
                        ),

                        "Fault_Status": fault_status,

                        "Bright_Region": (
                            hotspot["zone"]
                            if hotspot else "Not found"
                        ),

                        "Relative_Intensity": (
                            hotspot["relative_intensity"]
                            if hotspot else None
                        )
                    })

                    annotated = draw_analysis(
                        frame,
                        prediction,
                        hotspot,
                        stable_prediction,
                        fault_status
                    )

                    preview.image(
                        annotated,
                        channels="BGR",
                        caption=(
                            f"Time: {timestamp:.2f}s | "
                            f"AI: {prediction['label'].upper()} | "
                            f"Stable: "
                            f"{stable_prediction['label'].upper()} | "
                            f"Status: {fault_status}"
                        ),
                        use_container_width=True
                    )

                    analysed_count += 1

                    status.write(
                        f"Analysed frames: {analysed_count} | "
                        f"Raw fault predictions: {raw_fault_count} | "
                        f"Stable fault predictions: {stable_fault_count} | "
                        f"Current status: {fault_status}"
                    )

                frame_index += 1

                if total_frames > 0:

                    progress.progress(
                        min(
                            frame_index / total_frames,
                            1.0
                        )
                    )

            cap.release()
            cap = None

            progress.progress(1.0)

            status.success("Video analysis completed.")

            if not results:

                st.warning(
                    "No frames could be analysed."
                )

                st.stop()

            results_df = pd.DataFrame(results)

            # --------------------------------------------------
            # VIDEO SUMMARY
            # --------------------------------------------------

            st.divider()
            st.header("Video Analysis Summary")

            total_analysed = len(results_df)

            raw_healthy_count = int(
                (results_df["Raw_Prediction"] == "healthy").sum()
            )

            raw_corroded_count = int(
                (results_df["Raw_Prediction"] == "corroded").sum()
            )

            stable_healthy_count = int(
                (results_df["Smoothed_Prediction"] == "healthy").sum()
            )

            stable_corroded_count = int(
                (results_df["Smoothed_Prediction"] == "corroded").sum()
            )

            suspected_count = int(
                (results_df["Fault_Status"] == "Suspected Fault").sum()
            )

            no_fault_count = int(
                (results_df["Fault_Status"] == "No Fault Detected").sum()
            )

            uncertain_count = int(
                (results_df["Fault_Status"] == "Uncertain").sum()
            )

            a, b, c, d = st.columns(4)

            a.metric("Frames Analysed", total_analysed)
            b.metric("Raw Corroded Predictions", raw_corroded_count)
            c.metric("Stable Corroded Predictions", stable_corroded_count)
            d.metric("Suspected Fault Frames", suspected_count)

            st.subheader("Fault Status Distribution")

            status_comparison = pd.DataFrame({
                "Fault Status": [
                    "Suspected Fault",
                    "No Fault Detected",
                    "Uncertain"
                ],
                "Number of Frames": [
                    suspected_count,
                    no_fault_count,
                    uncertain_count
                ]
            })

            st.dataframe(
                status_comparison,
                use_container_width=True
            )

            st.bar_chart(
                status_comparison.set_index("Fault Status")
            )

            latest_status = results_df.iloc[-1]["Fault_Status"]

            show_fault_status(latest_status)

            st.caption(
                f"Suspected fault: {suspected_count} frames | "
                f"No fault detected: {no_fault_count} frames | "
                f"Uncertain: {uncertain_count} frames"
            )

            # --------------------------------------------------
            # VIDEO DIAGNOSIS
            # --------------------------------------------------

            show_video_diagnosis(results_df)

            # --------------------------------------------------
            # FAULT PATTERN ANALYSIS
            # --------------------------------------------------

            show_fault_pattern_analysis(results_df)

            # --------------------------------------------------
            # RAW AI VS SMOOTHED RESULTS
            # --------------------------------------------------

            st.divider()
            st.subheader("Raw AI vs Smoothed Results")

            comparison = pd.DataFrame({

                "Prediction Type": [
                    "Raw AI",
                    "Smoothed"
                ],

                "Healthy": [
                    raw_healthy_count,
                    stable_healthy_count
                ],

                "Corroded": [
                    raw_corroded_count,
                    stable_corroded_count
                ]
            })

            st.dataframe(
                comparison,
                use_container_width=True
            )

            chart_data = comparison.set_index(
                "Prediction Type"
            )

            st.bar_chart(chart_data)

            # --------------------------------------------------
            # RAW AI CONFIDENCE TIMELINE
            # --------------------------------------------------

            st.subheader("Raw AI Confidence Timeline")

            timeline = results_df[
                [
                    "Time_seconds",
                    "Raw_Confidence"
                ]
            ].set_index("Time_seconds")

            st.line_chart(timeline)

            # --------------------------------------------------
            # SMOOTHED PREDICTION TIMELINE
            # --------------------------------------------------

            st.subheader("Smoothed Prediction Timeline")

            stable_timeline = results_df[
                [
                    "Time_seconds",
                    "Smoothed_Fault_Detected"
                ]
            ].copy()

            stable_timeline[
                "Smoothed_Fault_Detected"
            ] = stable_timeline[
                "Smoothed_Fault_Detected"
            ].astype(int)

            stable_timeline = stable_timeline.set_index(
                "Time_seconds"
            )

            st.line_chart(stable_timeline)

            # --------------------------------------------------
            # FAULT STATUS TIMELINE
            # --------------------------------------------------

            st.subheader("Fault Status Timeline")

            status_values = {
                "No Fault Detected": 0,
                "Uncertain": 1,
                "Suspected Fault": 2
            }

            status_timeline = results_df[
                [
                    "Time_seconds",
                    "Fault_Status"
                ]
            ].copy()

            status_timeline["Status_Code"] = (
                status_timeline["Fault_Status"].map(
                    status_values
                )
            )

            status_timeline = status_timeline[
                [
                    "Time_seconds",
                    "Status_Code"
                ]
            ].set_index("Time_seconds")

            st.line_chart(status_timeline)

            st.caption(
                "Status codes: 0 = No Fault Detected, "
                "1 = Uncertain, 2 = Suspected Fault."
            )

            # --------------------------------------------------
            # FRAME-BY-FRAME RESULTS
            # --------------------------------------------------

            st.subheader("Frame-by-Frame Results")

            st.dataframe(
                results_df,
                use_container_width=True
            )

            make_csv_download(
                results_df,
                "motor_video_analysis_with_fault_status.csv"
            )

            st.caption(
                "Raw predictions are produced directly by ResNet18. "
                "Smoothed predictions use majority voting over the "
                "selected number of analysed frames. Fault status "
                "requires at least 80% agreement in a complete window. "
                "These are model-based decisions and do not confirm "
                "a physical motor fault."
            )

        finally:

            if cap is not None:
                cap.release()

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
