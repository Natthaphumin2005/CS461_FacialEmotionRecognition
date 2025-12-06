# EMOTION RECOGNITION
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers, backend as K
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import os

# LOAD & PREPARE DATA
train_dir = 'dataset/train'
val_dir = 'dataset/test'

# ปรับ Augmentation 
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,        
    width_shift_range=0.2,    
    height_shift_range=0.2,   
    zoom_range=0.2,           
    brightness_range=[0.8, 1.2],  
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    color_mode='grayscale',
    batch_size=64,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(48, 48),
    color_mode='grayscale',
    batch_size=64,
    class_mode='categorical'
)

# 2️DEFINE MODEL
model = Sequential([
    # Block 1 (เพิ่ม filter เพื่อให้จับรายละเอียด micro-expression ได้)
    Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1), padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    #Block 2
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    #Block 3
    Conv2D(256, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(256, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.3),

    #Dense Layer
    Flatten(),
    Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),

    Dense(7, activation='softmax')
])

# F1
def f1_score(y_true, y_pred):
    y_pred = K.round(y_pred)
    tp = K.sum(K.cast(y_true * y_pred, 'float'), axis=0)
    fp = K.sum(K.cast((1 - y_true) * y_pred, 'float'), axis=0)
    fn = K.sum(K.cast(y_true * (1 - y_pred), 'float'), axis=0)
    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())
    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return K.mean(f1)

# COMPILE MODEL
optimizer = Adam(learning_rate=0.00003)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy', f1_score]
)

# CLASS WEIGHTS 
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))


# CALLBACKS
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# TRAIN MODEL
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=50,               
    callbacks=callbacks
)

# PLOT & SAVE TRAINING GRAPHS
os.makedirs("results", exist_ok=True)

plt.figure(figsize=(10,5))
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Training vs Validation Accuracy', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('results/accuracy_graph.png')
plt.show()

plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='Train Loss', color='red')
plt.plot(history.history['val_loss'], label='Validation Loss', color='green')
plt.title('Training vs Validation Loss', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('results/loss_graph.png')
plt.show()

print("บันทึกกราฟเรียบร้อย: results/accuracy_graph.png และ results/loss_graph.png")

# EVALUATE MODEL
val_generator.reset()
Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)
target_names = list(val_generator.class_indices.keys())

report = classification_report(val_generator.classes, y_pred, target_names=target_names, output_dict=True)
df_report = pd.DataFrame(report).transpose()
df_report.to_csv('results/classification_report.csv', index=True)

cm = confusion_matrix(val_generator.classes, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix (Test Set)')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png')
plt.close()

print("บันทึก Confusion Matrix และ Classification Report แล้ว!")

# SAVE MODEL & METRICS
model.save('emotion_model.h5')
pd.DataFrame(history.history).to_csv('results/training_metrics.csv', index=False)

final_acc = history.history['val_accuracy'][-1] * 100
final_f1 = history.history['val_f1_score'][-1] * 100 if 'val_f1_score' in history.history else 0

print(f"\nTraining Completed!")
print(f"Final Validation Accuracy: {final_acc:.2f}% | F1-Score: {final_f1:.2f}%")
print(f"Files saved in /results folder")
