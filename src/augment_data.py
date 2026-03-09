import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, save_img

# Paths
base_dir = "dataset"
input_folder = os.path.join(base_dir, "non_plastic")
output_folder = os.path.join(base_dir, "non_plastic_aug")

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Image augmentation generator
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Count
count = 0

# Loop through all images
for img_name in os.listdir(input_folder):
    if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(input_folder, img_name)
        img = load_img(img_path)
        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)
        
        i = 0
        for batch in datagen.flow(x, batch_size=1, save_to_dir=output_folder,
                                  save_prefix="aug", save_format="jpg"):
            i += 1
            count += 1
            if i >= 10:  # generate 10 augmented images per original
                break

print(f"✅ Data augmentation completed! {count} new images created in '{output_folder}'")
