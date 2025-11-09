#include <Arduino.h>
#include <Wire.h>

// TensorFlow Lite Micro core headers
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

// Model bytes array and scaler params (generated in Phase 5/6)
#include "gesture_model_data.cc"   // g_gesture_model_data, g_gesture_model_data_len
#include "scaler_params.h"         // kScalerMean, kScalerScale, kInputScale, kInputZeroPoint, kFeatureDim, kLabelNames

namespace {
// Adjust arena size after measuring usage; 60KB is a safe starting point for this tiny model
constexpr int kTensorArenaSize = 60 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];
}

static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;

// ---- User-configurable hardware mapping ----
// Set your actual ADC pins for the 4 flex sensors
static constexpr int kFlexPin0 = A0;
static constexpr int kFlexPin1 = A3; // adjust to your board
static constexpr int kFlexPin2 = A4; // adjust to your board
static constexpr int kFlexPin3 = A5; // adjust to your board

// I2C pins (ESP32 defaults: SDA=21, SCL=22). Override if needed.
static constexpr int kI2cSda = 21;
static constexpr int kI2cScl = 22;

// MPU6050 I2C address
static constexpr uint8_t kMpuAddr = 0x68;

// ---- Minimal MPU6050 helpers ----
static bool writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(kMpuAddr);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

static bool readRegisters(uint8_t startReg, uint8_t* buffer, size_t len) {
  Wire.beginTransmission(kMpuAddr);
  Wire.write(startReg);
  if (Wire.endTransmission(false) != 0) return false;
  size_t read = Wire.requestFrom((int)kMpuAddr, (int)len);
  if (read != len) return false;
  for (size_t i = 0; i < len; ++i) buffer[i] = Wire.read();
  return true;
}

static bool initImu() {
  // Wake up device: PWR_MGMT_1 (0x6B) = 0
  if (!writeRegister(0x6B, 0x00)) return false;
  // Set gyro full-scale ±250 deg/s: GYRO_CONFIG (0x1B) = 0
  if (!writeRegister(0x1B, 0x00)) return false;
  // Set accel full-scale ±2g: ACCEL_CONFIG (0x1C) = 0
  if (!writeRegister(0x1C, 0x00)) return false;
  delay(50);
  return true;
}

static bool readImu(float& ax, float& ay, float& az, float& gx, float& gy, float& gz) {
  // Read 14 bytes from ACCEL_XOUT_H (0x3B)
  uint8_t buf[14];
  if (!readRegisters(0x3B, buf, sizeof(buf))) return false;
  auto toInt16 = [&](int idx) -> int16_t {
    return (int16_t)((buf[idx] << 8) | buf[idx + 1]);
  };
  int16_t raw_ax = toInt16(0);
  int16_t raw_ay = toInt16(2);
  int16_t raw_az = toInt16(4);
  // int16_t raw_temp = toInt16(6);
  int16_t raw_gx = toInt16(8);
  int16_t raw_gy = toInt16(10);
  int16_t raw_gz = toInt16(12);

  // Scale factors: ±2g => 16384 LSB/g, ±250 dps => 131 LSB/(deg/s)
  ax = (float)raw_ax / 16384.0f;
  ay = (float)raw_ay / 16384.0f;
  az = (float)raw_az / 16384.0f;
  gx = (float)raw_gx / 131.0f;
  gy = (float)raw_gy / 131.0f;
  gz = (float)raw_gz / 131.0f;
  return true;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  Serial.println("CareCom ESP32 TFLM demo starting...");

  Wire.begin(kI2cSda, kI2cScl);
  if (!initImu()) {
    Serial.println("MPU6050 init failed");
  }

  const tflite::Model* model = tflite::GetModel(g_gesture_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("Model schema %d not equal to supported %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  g_interpreter = &static_interpreter;

  TfLiteStatus alloc_status = g_interpreter->AllocateTensors();
  if (alloc_status != kTfLiteOk) {
    Serial.println("AllocateTensors failed");
    return;
  }

  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  Serial.printf("Input: type=%d dims=%d\n", g_input->type, g_input->dims->size);
}

// Example: Fill features f0..fN from sensors, then preprocess and invoke
void loop() {
  // Expected feature mapping: [flex0, flex1, flex2, flex3, ax, ay, az, gx, gy, gz]
  float raw_features[kFeatureDim] = {0};

  // 4 flex sensors: ADC 0..4095 -> normalize to 0..1
  raw_features[0] = analogRead(kFlexPin0) / 4095.0f;
  raw_features[1] = analogRead(kFlexPin1) / 4095.0f;
  raw_features[2] = analogRead(kFlexPin2) / 4095.0f;
  raw_features[3] = analogRead(kFlexPin3) / 4095.0f;

  // 6 IMU features
  float ax, ay, az, gx, gy, gz;
  if (readImu(ax, ay, az, gx, gy, gz)) {
    raw_features[4] = ax;
    raw_features[5] = ay;
    raw_features[6] = az;
    raw_features[7] = gx;
    raw_features[8] = gy;
    raw_features[9] = gz;
  } else {
    Serial.println("IMU read failed");
  }

  // 1) Standardize using training scaler
  float standardized[kFeatureDim];
  for (int i = 0; i < kFeatureDim; ++i) {
    standardized[i] = (raw_features[i] - kScalerMean[i]) / kScalerScale[i];
  }

  // 2) Quantize to int8 using model input quant params
  int8_t* in = g_input->data.int8;
  for (int i = 0; i < kFeatureDim; ++i) {
    const float q = standardized[i] / kInputScale + static_cast<float>(kInputZeroPoint);
    int32_t qi = static_cast<int32_t>(lrintf(q));
    if (qi > 127) qi = 127;
    if (qi < -128) qi = -128;
    in[i] = static_cast<int8_t>(qi);
  }

  // 3) Inference
  if (g_interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    delay(1000);
    return;
  }

  // 4) Read output (int8 logits), find argmax
  const int8_t* out = g_output->data.int8;
  int best_idx = 0;
  int best_val = out[0];
  for (int i = 1; i < kNumClasses; ++i) {
    if (out[i] > best_val) { best_val = out[i]; best_idx = i; }
  }

  Serial.printf("Pred: %d (%s) raw=%d\n", best_idx, kLabelNames[best_idx], best_val);
  delay(1000);
}


