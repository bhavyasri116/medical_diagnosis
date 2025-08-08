import os
import numpy as np
import pydicom
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# Step 1: Load and preprocess DICOM images
def load_dicom_images(dataset_path, categories):
    images = []
    labels = []
    
    print("🧠 Loading DICOM images...")
    for category in categories:
        category_path = os.path.join(dataset_path, category)
        if not os.path.exists(category_path):
            print(f"❌ Folder not found: {category_path}")
            continue

        count = 0
        for patient_folder in os.listdir(category_path):
            patient_path = os.path.join(category_path, patient_folder)
            for file in os.listdir(patient_path):
                if file.endswith(".dcm"):
                    try:
                        dcm_path = os.path.join(patient_path, file)
                        ds = pydicom.dcmread(dcm_path)
                        img = ds.pixel_array
                        img_resized = cv2.resize(img, (128, 128))
                        img_normalized = img_resized.astype(np.float32) / 255.0  # Normalize
                        images.append(img_normalized)
                        labels.append(category)
                        count += 1
                    except Exception as e:
                        print(f"⚠️ Error in {dcm_path}: {e}")
        print(f"✅ Loaded {count} images from category {category}")

    print(f"🔍 Total samples loaded: {len(images)}")
    print(f"Unique labels found: {set(labels)}")
    return np.array(images), np.array(labels)

# Step 2: Path and categories
import os

# Correct full path to the data directory
data_set = r"D:\medical_diagnosis\medical_diagnosis\Alzheimers disease MRI images"
categories = ['AD', 'MCI', 'NC']

# Step 3: Load data
images, labels = load_dicom_images(data_set,categories)

# Step 4: Encode labels and reshape images
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
images = images.reshape(-1, 128, 128, 1)  # Add channel dimension

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42)
y_train = to_categorical(y_train, num_classes=3)
y_test = to_categorical(y_test, num_classes=3)

# Step 6: Define CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')  # 3 classes: AD, MCI, NC
])

# Step 7: Compile and train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(patience=5, restore_best_weights=True)
model.fit(X_train, y_train, epochs=20, batch_size=16, validation_split=0.2, callbacks=[early_stop])

# Step 8: Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"📊 Test Accuracy: {accuracy * 100:.2f}%")

# Step 9: Save model
model.save("alzheimers_cnn_model.h5")
print("✅ Model saved as alzheimers_cnn_model.h5")
