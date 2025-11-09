import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf


MODELS_DIR = Path(__file__).resolve().parent / "models"


def load_artifacts():
    scaler = joblib.load(MODELS_DIR / "feature_scaler.pkl")
    with open(MODELS_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_to_idx = json.load(f)
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    model = tf.keras.models.load_model(MODELS_DIR / "best_model.h5")
    return scaler, idx_to_label, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True, help="Comma-separated feature vector, e.g. '0.1,0.2,0.3,...'")
    args = parser.parse_args()

    scaler, idx_to_label, model = load_artifacts()
    feats = np.array([float(x.strip()) for x in args.sample.split(',')], dtype=np.float32)
    x = feats.reshape(1, -1)
    x = scaler.transform(x).astype(np.float32)
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = idx_to_label[pred_idx]
    print("Pred:", pred_label, "probs:", np.round(probs, 3))


if __name__ == "__main__":
    main()


