#include <Arduino.h>
#include <eloquent_tinyml.h>
#include <tflm_esp32.h>
#include "../../include/model_data.h"

// Model size constant
#define TENSOR_ARENA_SIZE 20*1024

// NEW (use your actual variable name)
Eloquent::tinyml::TensorFlowLite<1, 1, TENSOR_ARENA_SIZE> ml(g_model_data);

void setup() {
  Serial.begin(115200);
  Serial.println("🚀 Initializing EloquentTinyML test...");

  if (!ml.begin()) {
    Serial.println("❌ Model failed to start!");
    while (true);
  }

  Serial.println("✅ Model initialized successfully!");
}

void loop() {
  float input = random(0, 255) / 255.0f;  // example normalized input
  float prediction = ml.predict(input);
  Serial.print("🤖 Prediction: ");
  Serial.println(prediction);
  delay(2000);
}
