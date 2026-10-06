# Leakage-Safe XSS Detection and Technique Classification

Ensemble (XGBoost + Random Forest + SVM) that detects XSS payloads, classifies the attack
technique, abstains when unsure, and adds an AI briefing layer.

## Run
    pip install -r requirements.txt
    python src/train_save.py        # fits models/xss_model.joblib from data/processed/corpus.csv
    python app.py                   # Flask dashboard  -> http://127.0.0.1:5000
    streamlit run app_streamlit.py  # Streamlit dashboard

Cross-validation / paper scripts live in `src/` (cv_core, train_detection, train_technique, ablation, uncertainty, confound_check, repeat_runs, figures).
