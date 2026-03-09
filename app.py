import os
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# ✅ Load trained model
model = tf.keras.models.load_model("models/plastic_detector_cnn.keras")

# ✅ Class labels
class_names = ['non_plastic', 'plastic']

# ✅ Function to predict a single image
def predict_image(img_path):
    try:
        img = image.load_img(img_path, target_size=(128, 128))  # ✅ FIXED SIZE
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array, verbose=0)

        # handle categorical model (2 outputs) or sigmoid model (1 output)
        if prediction.shape[-1] == 2:
            predicted_class = class_names[np.argmax(prediction)]
            confidence = np.max(prediction)
        else:
            predicted_class = class_names[int(prediction[0][0] > 0.5)]
            confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

        return predicted_class, confidence
    except Exception as e:
        return f"Error: {e}", 0

# ✅ Routes
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="No file uploaded")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="No selected file")

        upload_folder = "static/uploads"
        os.makedirs(upload_folder, exist_ok=True)
        filepath = os.path.join(upload_folder, file.filename)
        file.save(filepath)

        predicted_class, confidence = predict_image(filepath)

        return render_template("index.html", 
                               image_path=filepath, 
                               predicted_class=predicted_class, 
                               confidence=round(confidence * 100, 2))
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
