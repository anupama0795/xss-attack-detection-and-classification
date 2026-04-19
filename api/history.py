from flask import jsonify
from api import bp
from ml.history_model import PredictionHistory

@bp.route("/history", methods=["GET"])
def history():
    rows = PredictionHistory.query.order_by(PredictionHistory.timestamp.desc()).limit(20).all()

    return jsonify([
        {
            "id": r.id,
            "timestamp": r.timestamp.isoformat(),
            "url": r.url,
            "prediction": r.prediction,
            "model_used": r.model_used
        }
        for r in rows
    ])
