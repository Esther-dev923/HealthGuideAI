import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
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

print("\nConstruction EfficientNetB0...")

base_model = EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation="relu")(x)
output = Dense(len(CLASSES), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print(f"Modèle prêt — {model.count_params():,} paramètres\n")

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "efficientnet_model.h5"),
        monitor="val_accuracy",
        save_best_only=True
    )
]

print("Entraînement EfficientNetB0...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

best_val = max(history.history["val_accuracy"])
print(f"\nEfficientNetB0 — meilleure précision : {best_val*100:.1f}%")
print(f"Modèle sauvegardé → model/efficientnet_model.h5")
print(f"\n--- COMPARAISON FINALE ---")
print(f"CNN maison       : 57.2%")
print(f"EfficientNetB0   : {best_val*100:.1f}%")
print(f"MobileNetV2      : 66.6%")