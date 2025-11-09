import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf


MODELS_DIR = Path(__file__).resolve().parent / "models"
TFLITE_DIR = Path(__file__).resolve().parent / "tflite"
TFLM_DIR = Path(__file__).resolve().parent / "tflm"


HEADER_TEMPLATE = """
#ifndef SCALER_PARAMS_H_
#define SCALER_PARAMS_H_

#include <cstdint>

// Auto-generated from training artifacts. Do not edit by hand.

static constexpr int kFeatureDim = {feature_dim};
static constexpr int kNumClasses = {num_classes};

// StandardScaler parameters: (x - mean) / scale
static const float kScalerMean[kFeatureDim] = {{
{means}
}};

static const float kScalerScale[kFeatureDim] = {{
{scales}
}};

// Quantization parameters for the TFLite int8 input tensor
static const float kInputScale = {input_scale}f;
static const int kInputZeroPoint = {input_zero_point};

// Label names in output index order
static const char* kLabelNames[kNumClasses] = {{
{labels}
}};

#endif  // SCALER_PARAMS_H_
""".strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite", default=str(TFLITE_DIR / "gesture_model_int8.tflite"))
    parser.add_argument("--out", default=str(TFLM_DIR / "scaler_params.h"))
    args = parser.parse_args()

    TFLM_DIR.mkdir(parents=True, exist_ok=True)

    # Load scaler and labels
    scaler = joblib.load(MODELS_DIR / "feature_scaler.pkl")
    with open(MODELS_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_to_idx = json.load(f)
    # Invert label map to get names in index order
    idx_to_label = {int(v): k for k, v in label_to_idx.items()}
    num_classes = len(idx_to_label)
    label_names = [idx_to_label[i] for i in range(num_classes)]

    feature_dim = int(scaler.mean_.shape[0])

    # Load quant params from the int8 TFLite
    interpreter = tf.lite.Interpreter(model_path=args.tflite)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    input_scale, input_zero_point = input_details["quantization"]

    # Format arrays
    means = ",\n".join(
        ["  " + ", ".join(f"{v:.8f}f" for v in scaler.mean_[i:i+8]) for i in range(0, feature_dim, 8)]
    )
    scales = ",\n".join(
        ["  " + ", ".join(f"{v:.8f}f" for v in scaler.scale_[i:i+8]) for i in range(0, feature_dim, 8)]
    )
    labels = ",\n".join([f"  \"{name}\"" for name in label_names])

    header = HEADER_TEMPLATE.format(
        feature_dim=feature_dim,
        num_classes=num_classes,
        means=means,
        scales=scales,
        input_scale=f"{input_scale:.10f}",
        input_zero_point=int(input_zero_point),
        labels=labels,
    )

    out_path = Path(args.out)
    out_path.write_text(header, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()


