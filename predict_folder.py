import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# ✅ Load trained model
model_path = "models/plastic_detector_cnn.keras"   # path to your saved model
model = tf.keras.models.load_model(model_path)

# ✅ Class labels (auto-detect if possible, else manually define)
class_names = ['non_plastic', 'plastic']

# ✅ Predict a single image
def predict_image(img_path):
    try:
        # Match training size (128x128)
        img = image.load_img(img_path, target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)

        # For multi-class softmax (2 outputs)
        predicted_index = np.argmax(prediction[0])
        confidence = np.max(prediction[0])

        predicted_class = class_names[predicted_index]
        return predicted_class, confidence
    except Exception as e:
        return f"Error: {e}", 0

# ✅ Predict all images in a folder
def predict_folder(folder_path):
    print(f"\n📂 Scanning folder: {folder_path}\n")

    if not os.path.exists(folder_path):
        print("❌ Folder not found!")
        return

    images_found = False
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            images_found = True
            img_path = os.path.join(folder_path, filename)
            predicted_class, confidence = predict_image(img_path)
            print(f"🖼️ {filename} → {predicted_class} ({confidence*100:.2f}% confidence)")

    if not images_found:
        print("⚠️ No image files (.jpg/.jpeg/.png) found in the folder.")

# ✅ Run directly
if __name__ == "__main__":
    folder_path = input("Enter folder path containing images: ").strip()
    predict_folder(folder_path)
