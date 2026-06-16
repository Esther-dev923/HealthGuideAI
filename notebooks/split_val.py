import os
import shutil
import random

random.seed(42)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["Acne", "Eczema", "Psoriasis", "Melanoma"]
VAL_RATIO = 0.2

for label in CLASSES:
    train_dir = os.path.join(BASE, "dataset", "train", label)
    val_dir   = os.path.join(BASE, "dataset", "val", label)

    os.makedirs(val_dir, exist_ok=True)

    images = [f for f in os.listdir(train_dir)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    random.shuffle(images)
    val_count = int(len(images) * VAL_RATIO)
    val_images = images[:val_count]

    for img in val_images:
        shutil.move(
            os.path.join(train_dir, img),
            os.path.join(val_dir, img)
        )

    train_remaining = len(os.listdir(train_dir))
    print(f"{label:12} → train: {train_remaining:4}  val: {val_count}")

print("\nSplit terminé !")