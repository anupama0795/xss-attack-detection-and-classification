import os
import joblib
import numpy as np
import pandas as pd

class ModelLoader:
    def __init__(self, model_path):
        self.model_path = model_path

        print(">>> Loading ML models from:", model_path)

        self.feature_list = joblib.load(os.path.join(model_path, "feature_list.pkl"))
        self.label_encoder = joblib.load(os.path.join(model_path, "label_encoder.pkl"))
        self.rf = joblib.load(os.path.join(model_path, "rf_model.pkl"))
        self.svm = joblib.load(os.path.join(model_path, "svm_model.pkl"))
        self.xgb = joblib.load(os.path.join(model_path, "xgb_model.pkl"))

    def _df(self, feature_vector):
        df = pd.DataFrame([feature_vector], columns=self.feature_list)
        return df

    def predict_with_explain(self, feature_vector):
        df = self._df(feature_vector)

        preds = []
        probs_list = []

        # ----- RF -----
        p = self.rf.predict(df)[0]
        preds.append(p)
        if hasattr(self.rf, "predict_proba"):
            probs_list.append(self.rf.predict_proba(df)[0])

        # ----- SVM -----
        p = self.svm.predict(df)[0]
        preds.append(p)
        if hasattr(self.svm, "predict_proba"):
            probs_list.append(self.svm.predict_proba(df)[0])

        # ----- XGB -----
        p = self.xgb.predict(df)[0]
        preds.append(p)
        if hasattr(self.xgb, "predict_proba"):
            probs_list.append(self.xgb.predict_proba(df)[0])

        # ---------- Majority vote ----------
        final = max(set(preds), key=preds.count)

        # ---------- Convert class index → class label ----------
        try:
            final_label = self.label_encoder.inverse_transform([final])[0]
        except Exception:
            final_label = str(final)

        # ---------- Average probabilities ----------
        if probs_list:
            avg = np.mean(np.array(probs_list), axis=0)
            probs = {
                self.label_encoder.classes_[i]: float(avg[i])
                for i in range(len(avg))
            }
        else:
            probs = {}

        # ---------- Dummy feature importance ----------
        top_features = [
            {"name": "url_special_characters", "value": 1, "importance": 0.73},
            {"name": "html_length", "value": 3, "importance": 0.21},
            {"name": "js_file", "value": 0, "importance": 0.06},
        ]

        return final_label, probs, "XGBoost", top_features


# ---------- Global loader ----------
model_loader = ModelLoader(model_path="ml/models")
