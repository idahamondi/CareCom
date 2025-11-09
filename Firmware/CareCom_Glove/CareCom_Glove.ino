#include <Arduino.h>
#include "../include/model_data.h"

void setup() {
  Serial.begin(115200);
  delay(2000);

  Serial.println("🚀 CareCom Glove system initializing...");
  Serial.println("✅ Model data successfully linked!");
}

void loop() {
  delay(2000);
  Serial.println("🤖 System running...");
}
