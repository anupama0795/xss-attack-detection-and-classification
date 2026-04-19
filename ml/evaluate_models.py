import os
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

print("Loading dataset...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.join(BASE_DIR, "dataset_66_with_attack_type.csv")
data = pd.read_csv(dataset_path)

# encode labels automatically
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(data["attack_type"])

# remove non-feature columns
X = data.drop(["attack_type", "class"], axis=1, errors="ignore")

print("Dataset loaded successfully")
print("Samples:", len(data))
print("Features:", X.shape[1])

print("\nLoading models...")

rf_model = joblib.load(os.path.join(BASE_DIR, "models", "rf_model.pkl"))
svm_model = joblib.load(os.path.join(BASE_DIR, "models", "svm_model.pkl"))
xgb_model = joblib.load(os.path.join(BASE_DIR, "models", "xgb_model.pkl"))

models = {
    "Random Forest": rf_model,
    "SVM": svm_model,
    "XGBoost": xgb_model
}

print("Models loaded successfully\n")

for name, model in models.items():
    print("===================================")
    print("Evaluating:", name)

    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)

    print("Accuracy:", round(accuracy, 4))
    print("\nClassification Report:")
    print(classification_report(y, y_pred))