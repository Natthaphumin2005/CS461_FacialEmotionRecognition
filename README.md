# Facial Emotion Recognition System (CS461 Project)
ระบบจำแนกอารมณ์จากใบหน้าด้วย Deep Learning
(Facial Emotion Recognition System using Deep Learning)

## Members (สมาชิกกลุ่ม)
1. ณัฐภูมินทร์ วิชาชาติ (1670705738)
2. ศรีเพชร วงบุญ (1670702065)
3. ธนกร องค์ไชย (1670702784)

## Description
โปรเจกต์นี้คือระบบจำแนกอารมณ์จากรูปภาพใบหน้า (Facial Emotion Recognition) พัฒนาด้วย Python และใช้โมเดล Deep Learning
- **Input:** รูปภาพใบหน้า (รองรับไฟล์ .jpg, .png, .jpeg)
- **Output:** ทำนายผลลัพธ์เป็น 7 อารมณ์หลัก (Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral)

## Tech Stack
- **Language:** Python
- **Web Framework:** Streamlit
- **Deep Learning:** TensorFlow / Keras
- **Image Processing:** Pillow/open cv

## Installation (การติดตั้ง)
1. Clone repository หรือดาวน์โหลดไฟล์ทั้งหมด
2. เปิด Terminal แล้วพิมพ์คำสั่งนี้เพื่อติดตั้ง Library:
   pip install streamlit numpy tensorflow pillow matplotlib pandas seaborn scikit-learn

## พิมพ์คำสั่งนี้ใน Terminal เพื่อเริ่มใช้งาน:
streamlit run app.py