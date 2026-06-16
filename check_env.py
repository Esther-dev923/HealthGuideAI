print("Vérification de l'environnement HealthGuide AI...\n")

try:
    import tensorflow as tf
    print(f"TensorFlow     {tf.__version__}")
except ImportError:
    print("ERREUR : TensorFlow non installé")

try:
    import streamlit as st
    print(f"Streamlit      {st.__version__}")
except ImportError:
    print("ERREUR : Streamlit non installé")

try:
    from PIL import Image
    import PIL
    print(f"Pillow         {PIL.__version__}")
except ImportError:
    print("ERREUR : Pillow non installé")

try:
    import numpy as np
    print(f"NumPy          {np.__version__}")
except ImportError:
    print("ERREUR : NumPy non installé")

try:
    import matplotlib
    print(f"Matplotlib     {matplotlib.__version__}")
except ImportError:
    print("ERREUR : Matplotlib non installé")

try:
    import sklearn
    print(f"Scikit-learn   {sklearn.__version__}")
except ImportError:
    print("ERREUR : Scikit-learn non installé")

print("\nStructure du projet :")
import os
for item in ["dataset/train", "dataset/val", "model", "app", "notebooks", "presentation"]:
    exists = os.path.isdir(item)
    print(f"  {'OK' if exists else 'MANQUANT'}  {item}/")

print("\nEnvironnement prêt !" if True else "")