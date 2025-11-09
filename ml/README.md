## CareCom Glove - Phase 5: Model Training (TinyML-ready)

This folder contains a minimal end-to-end pipeline to train a small gesture classifier, convert it to int8 TensorFlow Lite, and emit a TensorFlow Lite Micro C array for ESP32.

### Folder layout
- `data/` – Place your CSV data here (see schema below)
- `models/` – Saved Keras model checkpoints
- `tflite/` – Exported `.tflite` models (float and int8)
- `tflm/` – Generated C array for TFLite Micro
- `train_gesture_model.py` – Train and evaluate
- `convert_to_tflm.py` – Convert `.tflite` to a `.cc` array file
- `export_scaler_header.py` – Export `scaler_params.h` (means, scales, labels, quant)
- `inference_demo.py` – Quick local inference sanity check
- `requirements.txt` – Python deps for this phase

### Quick start
1) Create/activate your Python env (already done in earlier phases).
2) Install deps:

```bash
pip install -r ml/requirements.txt
```

3) Train (uses synthetic data if none is found):

```bash
python ml/train_gesture_model.py --epochs 30 --gestures 5
```

This will produce:
- `tflite/gesture_model_int8.tflite`
- `tflm/gesture_model_data.cc` (after step 4)

4) Generate TFLite Micro C array:

```bash
python ml/convert_to_tflm.py --tflite ml/tflite/gesture_model_int8.tflite --out ml/tflm/gesture_model_data.cc --array_name g_gesture_model_data
```

5) Local inference sanity check (uses the saved scaler + labels):
6) Export scaler header for firmware:

```bash
python ml/export_scaler_header.py --tflite ml/tflite/gesture_model_int8.tflite --out ml/tflm/scaler_params.h
```

You can now include both `ml/tflm/gesture_model_data.cc` and `ml/tflm/scaler_params.h` in your ESP32 project. See `ml/tflm/esp32_inference_example.cpp` for a minimal loop using TFLM.

```bash
python ml/inference_demo.py --sample "0.12,0.45,0.33,0.09,0.81,0.01,0.02,0.03,0.04,0.05,0.06"
```

### Dataset schema
You can train with your own CSV files placed under `ml/data/train/` and `ml/data/val/` (and optionally `ml/data/test/`). The pipeline expects a flat, per-gesture feature vector with a label.

Required columns:
- `label` – string or integer label (e.g., `WATER`, `PAIN`, `SOS` or `0`, `1`, `2`)
- Feature columns: `f0, f1, ..., fN` (N must match across files)

Notes:
- If your raw data is time series, precompute summary features (e.g., mean/std/min/max for each sensor channel) per gesture instance to fit this flat format. For phase 5 we keep the model tiny and simple; for richer temporal modeling we can add 1D CNN later.
- The scripts will automatically infer the number of features and the label set.

Example (CSV header):

```text
label,f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10
WATER,0.11,0.22,0.33,0.10,0.55,0.01,0.02,0.03,0.04,0.05,0.06
PAIN,0.50,0.40,0.60,0.20,0.10,0.02,0.03,0.01,0.00,0.05,0.10
```

### Training options
Common flags:
- `--epochs` (default 25)
- `--batch_size` (default 64)
- `--gestures` (only used for synthetic data; default 5)
- `--feature_dim` (only for synthetic data; default 11)

Artifacts saved:
- `models/best_model.keras` – best val accuracy
- `tflite/gesture_model_float.tflite` – float model
- `tflite/gesture_model_int8.tflite` – int8 quantized model (with int8 inputs/outputs)
- `models/label_map.json` – label to index map
- `models/feature_scaler.pkl` – StandardScaler for preprocessing

### ESP32 (TinyML) integration notes (preview for Phase 6)
- Include `gesture_model_data.cc` in your ESP32 project.
- Use TFLite Micro with an arena size typically 20–60 KB (depends on gestures and layers). Start ~60 KB.
- Ensure your firmware feeds features in the same order and scaled with the saved `StandardScaler` parameters. Either: re-implement the scaler on-device (subtract mean, divide by std per feature), or bake normalized constants at compile time.
- Input tensor: int8. Map your float features x to int8 by applying the same scaler and then the TFLite quant params: `x_int8 = x_float / input_scale + input_zero_point`. The interpreter provides these values at runtime; we also print them during conversion.

### Next steps
- Replace synthetic data with your real CSVs in `data/`.
- If you need temporal modeling, we can switch to a 1D CNN with tiny depth and maintain TFLM compatibility.
- Calibrate per-user by fine-tuning the scaler means/stds or training a small output layer only.


