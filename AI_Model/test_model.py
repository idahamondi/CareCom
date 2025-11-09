import numpy as np
import tensorflow as tf

print("🚀 Model testing started...")

# Load the trained model
model = tf.keras.models.load_model("model.h5")
print("✅ Model loaded successfully!")

# Define some test inputs (flex sensor values)
# You can modify these to simulate different hand positions
test_samples = np.array([
    [0.0, 0.0],   # Example: Gesture A
    [0.25, 0.50], # Example: Gesture B
    [1.0, 1.0],   # Example: Gesture B
    [0.75, 0.75], # Example: Gesture C
])

# Make predictions
predictions = model.predict(test_samples)
predicted_classes = np.argmax(predictions, axis=1)

# Load label encoder to decode predictions (if saved)
# For now, we manually map them based on your dataset order
class_names = ['A', 'B', 'C']

print("\n🧾 Test Predictions:")
for i, sample in enumerate(test_samples):
    print(f"Input {sample} → Predicted gesture: {class_names[predicted_classes[i]]}")

print("\n✅ Model test completed successfully!")
