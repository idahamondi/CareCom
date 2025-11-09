import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf


DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
TFLITE_DIR = Path(__file__).resolve().parent / "tflite"


def find_csvs() -> Tuple[List[Path], List[Path]]:
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    train_files = sorted(train_dir.glob("*.csv")) if train_dir.exists() else []
    val_files = sorted(val_dir.glob("*.csv")) if val_dir.exists() else []
    return train_files, val_files


def load_csvs(files: List[Path]) -> pd.DataFrame:
    frames = []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
    return pd.concat(frames, axis=0, ignore_index=True) if frames else pd.DataFrame()


def generate_synthetic_dataset(num_samples: int, num_classes: int, feature_dim: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(num_samples, feature_dim)).astype(np.float32)
    centers = rng.normal(loc=0.0, scale=2.5, size=(num_classes, feature_dim)).astype(np.float32)
    y_int = rng.integers(0, num_classes, size=(num_samples,))
    X = X + centers[y_int]
    cols = [f"f{i}" for i in range(feature_dim)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "label", y_int)
    return df


def prepare_dataframes(args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_files, val_files = find_csvs()
    if not train_files:
        # Fallback to synthetic data
        synthetic = generate_synthetic_dataset(num_samples=3000, num_classes=args.gestures, feature_dim=args.feature_dim)
        train_df, val_df = train_test_split(synthetic, test_size=0.2, random_state=42, stratify=synthetic["label"])
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
    train_df = load_csvs(train_files)
    if not val_files:
        train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df["label"])
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
    val_df = load_csvs(val_files)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def encode_labels(labels: pd.Series) -> Tuple[np.ndarray, dict]:
    unique = sorted(labels.unique())
    label_to_idx = {str(l): i for i, l in enumerate(unique)}
    y = labels.astype(str).map(label_to_idx).values.astype(np.int32)
    return y, label_to_idx


def build_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = tf.keras.layers.Dense(64, activation="relu")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def to_tflite_int8(model: tf.keras.Model, scaler: StandardScaler, X_rep: np.ndarray, save_dir: Path) -> Tuple[Path, Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    float_path = save_dir / "gesture_model_float.tflite"
    int8_path = save_dir / "gesture_model_int8.tflite"

    # Float model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    float_path.write_bytes(tflite_model)

    # Int8 quantization with representative dataset
    def representative_dataset():
        for i in range(min(500, X_rep.shape[0])):
            x = X_rep[i:i+1].astype(np.float32)
            yield [x]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_quant_model = converter.convert()
    int8_path.write_bytes(tflite_quant_model)

    # Log scales/zero-points for reference
    interpreter = tf.lite.Interpreter(model_path=str(int8_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    print("Int8 input scale:", input_details["quantization"][0], "zero_point:", input_details["quantization"][1])
    print("Int8 output scale:", output_details["quantization"][0], "zero_point:", output_details["quantization"][1])
    return float_path, int8_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gestures", type=int, default=5, help="Used only for synthetic data")
    parser.add_argument("--feature_dim", type=int, default=11, help="Used only for synthetic data")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TFLITE_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df = prepare_dataframes(args)
    feature_cols = [c for c in train_df.columns if c != "label"]

    y_train, label_to_idx = encode_labels(train_df["label"])
    y_val = val_df["label"].astype(str).map(label_to_idx).values.astype(np.int32)
    num_classes = len(label_to_idx)

    with open(MODELS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, indent=2)

    X_train = train_df[feature_cols].values.astype(np.float32)
    X_val = val_df[feature_cols].values.astype(np.float32)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    joblib.dump(scaler, MODELS_DIR / "feature_scaler.pkl")

    model = build_model(input_dim=X_train.shape[1], num_classes=num_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "best.weights.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
        callbacks=callbacks,
    )
    print("Best val acc:", max(history.history.get("val_accuracy", [0.0])))

    # Ensure best weights are loaded, then save a full H5 model for inference utilities
    model.load_weights(MODELS_DIR / "best.weights.h5")
    full_model_path = MODELS_DIR / "best_model.h5"
    model.save(full_model_path)

    # Eval
    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    print(classification_report(y_val, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_val, y_pred))

    # Export TFLite (float & int8)
    to_tflite_int8(model, scaler, X_train, TFLITE_DIR)

    print("\nArtifacts written to:")
    print(" -", MODELS_DIR)
    print(" -", TFLITE_DIR)


if __name__ == "__main__":
    main()


