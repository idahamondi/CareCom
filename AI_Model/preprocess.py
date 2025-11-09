import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Example input CSV (replace with your dataset later)
raw_data = {
    "flex1": [120, 130, 140, 150, 160],
    "flex2": [200, 210, 205, 215, 220],
    "label": ["A", "B", "A", "C", "B"]
}

df = pd.DataFrame(raw_data)
df.to_csv("data/raw_flex_data.csv", index=False)
print("✅ Raw data saved to data/raw_flex_data.csv")

# --- Clean the data ---
df = df.dropna()
print("✅ Cleaned data (no missing values):")
print(df.head())

df.to_csv("data/cleaned_flex_data.csv", index=False)
print("✅ Cleaned data saved to data/cleaned_flex_data.csv")

# --- Normalize numeric columns ---
scaler = MinMaxScaler()
df[["flex1", "flex2"]] = scaler.fit_transform(df[["flex1", "flex2"]])
print("✅ Normalized data:")
print(df.head())

df.to_csv("data/normalized_flex_data.csv", index=False)
print("✅ Normalized data saved to data/normalized_flex_data.csv")
