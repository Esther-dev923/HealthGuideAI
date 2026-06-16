import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "model", "healthguide_model.h5")
IMG_SIZE   = (224, 224)
CLASSES    = ["Acne", "Eczema", "Melanoma", "Psoriasis"]

model = None

def load():
    global model
    if model is None:
        model = load_model(MODEL_PATH)
    return model

def predict(img_path):
    m = load()

    img = image.load_img(img_path, target_size=IMG_SIZE)
    arr = image.img_to_array(img)
    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)

    predictions = m.predict(arr, verbose=0)
    probs       = predictions[0]

    result = {
        "condition":   CLASSES[np.argmax(probs)],
        "confidence":  round(float(np.max(probs)) * 100, 1),
        "all_probs":   {cls: round(float(p) * 100, 1)
                        for cls, p in zip(CLASSES, probs)}
    }
    return result

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage : python app/predict.py <chemin_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print(f"Image non trouvée : {img_path}")
        sys.exit(1)

    print(f"\nAnalyse de : {img_path}\n")
    result = predict(img_path)

    print(f"Condition   : {result['condition']}")
    print(f"Confiance   : {result['confidence']}%")
    print(f"\nToutes les probabilités :")
    for cls, prob in result['all_probs'].items():
        bar = "█" * int(prob / 5)
        print(f"  {cls:12} {prob:5.1f}%  {bar}")