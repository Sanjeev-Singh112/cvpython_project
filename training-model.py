import os
import cv2 as cv
import numpy as np
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

# -------------------------------
# CONFIG
# -------------------------------
DATA_DIR = 'dataset'
CATEGORIES = ['happy', 'sad', 'angry']
IMG_SIZE = 48

# -------------------------------
# LOAD DATA
# -------------------------------
features = []
labels = []

for category in CATEGORIES:
    path = os.path.join(DATA_DIR, category)
    label = CATEGORIES.index(category)

    for img in os.listdir(path):
        img_path = os.path.join(path, img)

        try:
            image = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
            image = cv.resize(image, (IMG_SIZE, IMG_SIZE))

            features.append(image)
            labels.append(label)

        except:
            pass

# -------------------------------
# CONVERT TO NUMPY
# -------------------------------
features = np.array(features)
labels = np.array(labels)

print("Features shape:", features.shape)
print("Labels shape:", labels.shape)

# -------------------------------
# NORMALIZE + RESHAPE
# -------------------------------
features = features / 255.0
features = features.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# -------------------------------
# SHUFFLE (IMPORTANT)
# -------------------------------
features, labels = shuffle(features, labels, random_state=42)

# -------------------------------
# TRAIN / TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

# -------------------------------
# BUILD MODEL
# -------------------------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras import Input
from tensorflow.keras.layers import Dropout


model = Sequential([
    Input(shape=(48,48,1)),

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),

    Flatten(),
    Dense(64, activation='relu'),
    Dense(len(CATEGORIES), activation='softmax')
])
Flatten(),
Dense(64, activation='relu'),
Dropout(0.5),   # 👈 ADD THIS
Dense(len(CATEGORIES), activation='softmax')

# -------------------------------
# COMPILE
# -------------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# TRAIN
# -------------------------------
model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# -------------------------------
# SAVE MODEL
# -------------------------------
model.save('emotion_model.keras')
epochs=20
print("✅ Model training complete and saved!")
