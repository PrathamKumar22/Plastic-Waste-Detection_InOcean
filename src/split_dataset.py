import os
import random
import shutil

# Original folders
base_dir = "dataset"
categories = ["plastic", "non_plastic"]

# New structure
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# Create directories if not exist
for category in categories:
    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(val_dir, category), exist_ok=True)

# Split ratio
split_ratio = 0.8  # 80% train, 20% val

for category in categories:
    folder = os.path.join(base_dir, category)
    images = os.listdir(folder)
    random.shuffle(images)

    split_point = int(len(images) * split_ratio)
    train_images = images[:split_point]
    val_images = images[split_point:]

    for img in train_images:
        src = os.path.join(folder, img)
        dst = os.path.join(train_dir, category, img)
        shutil.copy(src, dst)

    for img in val_images:
        src = os.path.join(folder, img)
        dst = os.path.join(val_dir, category, img)
        shutil.copy(src, dst)

print("✅ Dataset split complete!")
print(f"Train: {train_dir}")
print(f"Val: {val_dir}")
