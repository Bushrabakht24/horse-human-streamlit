import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, VGG16
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt

# -----------------------------
# Dataset path (change if needed)
# -----------------------------
DATASET_PATH = "horse-or-human"  # folder containing 'horses' and 'humans'

# -----------------------------
# Parameters
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5

# -----------------------------
# Data generators
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    r'C:\Users\Administrator\Desktop\transfer\horse-or-human',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    r'C:\Users\Administrator\Desktop\transfer\horse-or-human',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# -----------------------------
# Function to create transfer learning model
# -----------------------------
def create_model(base_model_class):
    base_model = base_model_class(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # freeze pretrained layers

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    output = Dense(1, activation="sigmoid")(x)  # binary classification

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# -----------------------------
# Train MobileNetV2
# -----------------------------
print("=== Training MobileNetV2 ===")
mobilenet_model = create_model(MobileNetV2)
history_mobilenet = mobilenet_model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# -----------------------------
# Train VGG16
# -----------------------------
print("=== Training VGG16 ===")
vgg16_model = create_model(VGG16)
history_vgg16 = vgg16_model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# -----------------------------
# Plot results for comparison
# -----------------------------
plt.figure(figsize=(10,5))

# Training Accuracy
plt.plot(history_mobilenet.history['accuracy'], label='MobileNetV2 Train')
plt.plot(history_mobilenet.history['val_accuracy'], label='MobileNetV2 Val')
plt.plot(history_vgg16.history['accuracy'], label='VGG16 Train')
plt.plot(history_vgg16.history['val_accuracy'], label='VGG16 Val')

plt.title("Training & Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# Save the trained MobileNetV2 model
mobilenet_model.save("horse_human_mobilenet.h5")
print("Model saved successfully!")
