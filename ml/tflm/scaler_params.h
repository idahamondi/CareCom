#ifndef SCALER_PARAMS_H_
#define SCALER_PARAMS_H_

#include <cstdint>

// Auto-generated from training artifacts. Do not edit by hand.

static constexpr int kFeatureDim = 11;
static constexpr int kNumClasses = 5;

// StandardScaler parameters: (x - mean) / scale
static const float kScalerMean[kFeatureDim] = {
  0.45970298f, -2.49921783f, -1.95031316f, 0.03604536f, 0.50624037f, -0.33915858f, 0.22414329f, 0.98997611f,
  0.82109773f, 1.08291247f, -0.22457227f
};

static const float kScalerScale[kFeatureDim] = {
  2.53653677f, 2.82611144f, 3.00574762f, 2.39703864f, 1.12071280f, 2.32936814f, 1.96191774f, 3.18947275f,
  1.53171022f, 3.83395891f, 1.80623302f
};

// Quantization parameters for the TFLite int8 input tensor
static const float kInputScale = 0.0243825018f;
static const int kInputZeroPoint = -11;

// Label names in output index order
static const char* kLabelNames[kNumClasses] = {
  "0",
  "1",
  "2",
  "3",
  "4"
};

#endif  // SCALER_PARAMS_H_