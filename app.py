import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import pandas as pd
import datetime
import os

# โหลดโมเดล
MODEL_PATH = "emotion_model.h5"

if not os.path.exists(MODEL_PATH):
    st.error("ไม่พบไฟล์โมเดล 'emotion_model.h5' กรุณาฝึกโมเดลก่อน")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

class_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happiness', 'Sadness',
    'Surprise', 'Neutral'
]

# ตั้งค่าหน้าเว็บหลัก
st.set_page_config(
    page_title="Facial Emotion Recognition",
    layout="wide"
)

st.title("ระบบจำแนกอารมณ์จากใบหน้า (Facial Emotion Recognition)")

# สร้าง Tabs
tab1, tab2, tab3 = st.tabs([
    "ทำนายอารมณ์",
    "ผลการฝึกโมเดล",
    "ข้อมูลเพิ่มเติม"
])

# TAB 1: ทำนายอารมณ์
with tab1:
    st.header("ทำนายอารมณ์จากภาพใบหน้า")

    uploaded_file = st.file_uploader(
        "อัปโหลดภาพใบหน้า (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="ภาพที่อัปโหลด", width=1200)

        img = Image.open(uploaded_file).convert('L')
        img = ImageOps.fit(img, (48, 48), Image.Resampling.LANCZOS)

        img_array = np.expand_dims(np.array(img) / 255.0, axis=(0, -1))

        preds = model.predict(img_array)
        emotion = class_labels[np.argmax(preds)]
        confidence = np.max(preds) * 100

        st.success(f"อารมณ์ที่ตรวจพบ: {emotion} ({confidence:.2f}%)")

        # กราฟ confidence
        fig, ax = plt.subplots(figsize=(12, 6), dpi=80) 
        ax.bar(class_labels, preds[0])
        plt.xticks(rotation=30)
        plt.ylabel("Confidence")
        st.pyplot(fig, use_container_width=False)

        # บันทึก log
        log = pd.DataFrame(
            [[datetime.datetime.now(), emotion, confidence]],
            columns=['Time', 'Emotion', 'Confidence']
        )

        log.to_csv(
            'history.csv',
            mode='a',
            header=not os.path.exists('history.csv'),
            index=False
        )

# TAB 2: ผลการฝึกโมเดล
with tab2:
    st.header("ผลการฝึกโมเดล (Training Results)")

    results_dir = "results"

    if not os.path.exists(results_dir):
        st.warning("ยังไม่มีโฟลเดอร์ผลลัพธ์ 'results' กรุณารัน train_model.py ก่อน")
    else:
        # CSS
        st.markdown("""
        <style>
        .stImage > img {
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        }
        .stSubheader {
            margin-top: 20px;
        }
        </style>
        """, unsafe_allow_html=True)

        # Accuracy / Loss
        acc_path = os.path.join(results_dir, "accuracy_graph.png")
        loss_path = os.path.join(results_dir, "loss_graph.png")

        st.subheader("ผลการเรียนรู้ของโมเดล")

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            if os.path.exists(acc_path):
                st.image(acc_path, caption="Training vs Validation Accuracy", use_container_width=True)
            else:
                st.info("ยังไม่มีไฟล์ accuracy_graph.png")

        with col2:
            if os.path.exists(loss_path):
                st.image(loss_path, caption="Training vs Validation Loss", use_container_width=True)
            else:
                st.info("ยังไม่มีไฟล์ loss_graph.png")

        st.markdown("---")

        # Confusion Matrix
        cm_path = os.path.join(results_dir, "confusion_matrix.png")

        if os.path.exists(cm_path):
            st.subheader("Confusion Matrix")
            st.image(cm_path, caption="Confusion Matrix", width=1200)
        else:
            st.info("ยังไม่มีไฟล์ confusion_matrix.png")

        st.markdown("---")

        # Classification Report
        report_path = os.path.join(results_dir, "classification_report.csv")

        if os.path.exists(report_path):
            st.subheader("Classification Report")
            df_report = pd.read_csv(report_path)
            st.dataframe(df_report, use_container_width=True, height=250)
        else:
            st.info("ยังไม่มีไฟล์ classification_report.csv")

        st.markdown("---")

        # Training Metrics
        metrics_path = os.path.join(results_dir, "training_metrics.csv")

        if os.path.exists(metrics_path):
            st.subheader("ค่า Accuracy และ Loss ต่อ Epoch")

            df_metrics = pd.read_csv(metrics_path)

            col3, col4 = st.columns(2, gap="large")

            with col3:
                st.caption("Accuracy per Epoch")
                st.line_chart(df_metrics[['accuracy', 'val_accuracy']], height=250, use_container_width=True)

            with col4:
                st.caption("Loss per Epoch")
                st.line_chart(df_metrics[['loss', 'val_loss']], height=250, use_container_width=True)
        else:
            st.info("ยังไม่มีไฟล์ training_metrics.csv")


# TAB 3: ข้อมูลเพิ่มเติม
with tab3:
    st.header("ข้อมูลเพิ่มเติมเกี่ยวกับโมเดล")

    st.markdown("""
    Model Type: Convolutional Neural Network (CNN)  
    Framework: TensorFlow + Keras  
    Dataset: FER-2013 (7 emotions)  
    Input Shape: 48x48 Grayscale  
    Optimizer: Adam (lr = 0.0003)  
    Epochs: 50
    Metrics: Accuracy, F1-Score  
    """)
