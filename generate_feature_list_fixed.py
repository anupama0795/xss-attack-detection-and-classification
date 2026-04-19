import pandas as pd
import joblib

CSV_PATH = "dataset_66_with_attack_type.csv"
OUTPUT_PATH = "models/feature_list.pkl"

df = pd.read_csv(CSV_PATH)

# Keep only feature columns (drop class & other non-feature cols)
drop_cols = ["attack_type", "class", "payload"]
feature_cols = [c for c in df.columns if c not in drop_cols]

print("Detected feature count =", len(feature_cols))
print(feature_cols)

# Save feature list
joblib.dump(feature_cols, OUTPUT_PATH)

print("\nfeature_list.pkl generated successfully!")
