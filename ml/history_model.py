from core.database import db
from datetime import datetime

class PredictionHistory(db.Model):
    __tablename__ = "prediction_history"

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    url = db.Column(db.String(512))
    prediction = db.Column(db.String(50))
    probabilities = db.Column(db.Text)
    features = db.Column(db.Text)
    model_used = db.Column(db.String(50))
