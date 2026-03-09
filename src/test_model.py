import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load trained model
model = tf.keras.models.load_model("models/plastic_detector_cnn.keras")

# Class labels
classes = ['non_plastic', 'plastic']

# Path to your test image
img_path = "sample_images/test.jpg"  # change this to your image path

# Preprocess
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
class_index = np.argmax(prediction)
print(f"✅ Prediction: {classes[class_index]} ({prediction[0][class_index]*100:.2f}% confidence)")
