import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE, "dataset", "train")
VAL_DIR   = os.path.join(BASE, "dataset", "val")
MODEL_DIR = os.path.join(BASE, "model")

IMG_SIZE = (224, 224)
BATCH    = 32
EPOCHS   = 10
CLASSES  = ["Acne", "Eczema", "Melanoma", "Psoriasis"]

print("Chargement des données...")

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2,
)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    classes=CLASSES,
    class_mode="categorical"
)

val_data = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    classes=CLASSES,
    class_mode="categorical"
)

print("\nConstruction du CNN maison...")

model = Sequential([
    # Couche 1 — détecte les contours
    Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),

    # Couche 2 — détecte les formes
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    # Couche 3 — détecte les patterns complexes
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    # Aplatir + classifier
    Flatten(),
    Dropout(0.4),
    Dense(128, activation="relu"),
    Dense(len(CLASSES), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "cnn_model.h5"),
        monitor="val_accuracy",
        save_best_only=True
    )
]

print("\nEntraînement CNN maison...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

best_val = max(history.history["val_accuracy"])
print(f"\nCNN maison — meilleure précision : {best_val*100:.1f}%")
print(f"Modèle sauvegardé → model/cnn_model.h5")
print(f"\n--- COMPARAISON ---")
print(f"CNN maison       : {best_val*100:.1f}%")
print(f"MobileNetV2      : 66.6%")
print(f"Meilleur modèle  : {'MobileNetV2' if best_val < 0.666 else 'CNN maison'}")