# train_model.py
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# === 1. Load normalized data ===
data = pd.read_csv("data/normalized_flex_data.csv")

print("✅ Loaded dataset:")
print(data.head())

# === 2. Prepare features and labels ===
X = data[["flex1", "flex2"]].values
y = data["label"]

# Encode labels A,B,C -> 0,1,2
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# === 3. Split into training and test sets ===
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# === 4. Define a small neural network model ===
model = keras.Sequential([
    keras.layers.Dense(8, input_shape=(2,), activation="relu"),
    keras.layers.Dense(6, activation="relu"),
    keras.layers.Dense(len(encoder.classes_), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# === 5. Train the model ===
print("\n🧠 Training model...")
history = model.fit(X_train, y_train, epochs=30, batch_size=2, verbose=0)

# === 6. Evaluate the model ===
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Model accuracy: {acc*100:.2f}%")

# === 7. Save model in .h5 and .tflite format ===
model.save("model.h5")

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Model saved as model.h5 and model.tflite")
print("✅ Classes:", encoder.classes_)
