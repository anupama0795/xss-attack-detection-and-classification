from flask import request, jsonify
from api import bp
from ml.loader import model_loader
from utils.extractor_68 import extract_full_features_from_payload, feature_list
from ml.history_model import db, PredictionHistory
import numpy as np

@bp.route("/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True, silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload"}), 400

        payload = data.get("payload", "").strip()
        if not payload:
            return jsonify({"error": "Empty payload"}), 400

        # Extract features
        features = extract_full_features_from_payload(payload)

        ordered_vector = [features.get(f, 0) for f in feature_list]

        # Predict
        pred, probs, model_used, top_features = model_loader.predict_with_explain(
            ordered_vector
        )

        # Clean prediction
        pred_str = str(pred)

        # Convert numpy floats → Python floats
        probs_clean = {k: float(v) for k, v in probs.items()} if probs else {}

        # Save to DB
        record = PredictionHistory(
            url=payload,
            prediction=pred_str,
            probabilities=str(probs_clean),
            features=str(features),
            model_used=model_used,
        )
        db.session.add(record)
        db.session.commit()

        return jsonify({
            "prediction": pred_str,
            "probabilities": probs_clean,
            "top_features": top_features,
            "model_used": model_used
        })

    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500
