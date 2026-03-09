import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Setup paths correctly ---
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # go one folder up from /src
train_dir = os.path.join(BASE_DIR, 'dataset', 'train')
val_dir = os.path.join(BASE_DIR, 'dataset', 'val')

# --- Check dataset paths ---
print(f"🧩 Training directory: {train_dir}")
print(f"🧩 Validation directory: {val_dir}")

# --- Create generators ---
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

print(f"✅ Found {train_generator.samples} training images across {train_generator.num_classes} classes.")
print(f"✅ Found {val_generator.samples} validation images.")

# --- Build CNN model ---
model = Sequential([
    tf.keras.Input(shape=(128, 128, 3)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_generator.num_classes, activation='softmax')
])

# --- Compile model ---
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- Train model ---
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator
)

# --- Save model ---
model_path = os.path.join(BASE_DIR, 'models', 'plastic_detector_cnn.keras')
os.makedirs(os.path.dirname(model_path), exist_ok=True)
model.save(model_path, include_optimizer=False)

print(f"🎉 Training complete! Model saved at: {model_path}")
