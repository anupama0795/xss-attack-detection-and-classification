import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

DATA = "dataset_66_with_attack_type.csv"

df = pd.read_csv(DATA)

# Drop columns that are NOT features
drop_cols = ["attack_type", "class", "payload"]
feature_cols = [c for c in df.columns if c not in drop_cols]

print("\nDetected features:", len(feature_cols))
print(feature_cols)

# Extract X, y
X = df[feature_cols]
y = df["attack_type"]

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Save encoder
joblib.dump(le, "models/label_encoder.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42
)

# TRAIN MODELS
print("\nTraining RandomForest...")
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, "models/rf_model.pkl")

print("Training XGBoost...")
xgb = XGBClassifier(
    objective="multi:softmax",
    num_class=len(le.classes_),
    eval_metric="mlogloss"
)
xgb.fit(X_train, y_train)
joblib.dump(xgb, "models/xgb_model.pkl")

#print("Training SVM... (might be slow)")
#svm = SVC(probability=True)
#svm.fit(X_train, y_train)
#joblib.dump(svm, "models/svm_model.pkl")

print("\nAll models saved successfully!")

# Test report
pred = xgb.predict(X_test)
print("\nClassification Report (XGBoost):")
print(classification_report(y_test, pred))
