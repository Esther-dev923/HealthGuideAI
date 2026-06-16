import os
import shutil

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLASSES = {
    "Acne": "Acne and Rosacea Photos",
    "Eczema": "Eczema Photos",
    "Psoriasis": "Psoriasis pictures Lichen Planus and related diseases",
    "Melanoma": "Melanoma Skin Cancer Nevi and Moles",
}

for split in ["train", "val"]:
    for label, source_folder in CLASSES.items():
        src = os.path.join(BASE, "dataset", split, source_folder)
        dst = os.path.join(BASE, "dataset", split, label)

        if not os.path.exists(src):
            print(f"MANQUANT : {src}")
            continue

        if os.path.exists(dst):
            print(f"DÉJÀ OK  : {dst}")
            continue

        shutil.copytree(src, dst)
        count = len(os.listdir(dst))
        print(f"COPIÉ    : {split}/{label} ({count} images)")

print("\nDataset prêt !")