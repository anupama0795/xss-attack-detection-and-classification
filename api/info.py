from flask import jsonify
from api import bp
from ml.loader import model_loader

@bp.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "feature_count": len(model_loader.feature_list),
        "models": ["RF", "SVM", "XGBoost"]
    })
