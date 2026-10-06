"""
predict.py - run one payload through the saved model. The web app calls predict().

Returns the ensemble verdict AND each classifier's individual confidence
(XGBoost / Random forest / SVM) so the dashboard can show model agreement.

The technique decision comes from the trained MODEL, not from rules.
labeler.label() is used only for deterministic feature extraction.
"""
import sys, numpy as np, joblib
sys.path.insert(0, 'src')
from features import lexical_features
from labeler import label
from scipy.sparse import hstack, csr_matrix

_B = joblib.load('models/xss_model.joblib')
_NAMES = ['XGBoost', 'Random forest', 'SVM']   # order matches train_save.make_ens()

def _val(v):
    if isinstance(v, bool): return float(v)
    try: return float(v)
    except Exception: return 0.0

def _vectorize(payload, prof, lex):
    src = {**lex, **{k: prof.get(k) for k in _B['dense_cols'] if k not in lex}}
    dense = np.array([[_val(src.get(c, 0)) for c in _B['dense_cols']]])
    ng = _B['vectorizer'].transform([payload])
    return hstack([ng, csr_matrix(_B['scaler'].transform(dense))]).tocsr()

def predict(payload):
    payload = str(payload)
    prof = label(payload)
    lex = lexical_features(payload)
    X = _vectorize(payload, prof, lex)

    det = [float(m.predict_proba(X)[0, 1]) for m in _B['detect_models']]   # per-model malicious prob
    dp = float(np.mean(det))
    out = {'payload': payload,
           'malicious_prob': round(dp, 3),
           'is_malicious': bool(dp >= 0.5),
           'obfuscation': {'depth': int(prof['obfuscation_depth']),
                           'is_obfuscated': bool(prof['is_obfuscated']),
                           'hidden_by_encoding': bool(prof['decode_changed'])}}
    if out['is_malicious']:
        tprobs = [m.predict_proba(X)[0] for m in _B['technique_models']]    # per-model class dist
        ens = np.mean(tprobs, axis=0); i = int(ens.argmax()); conf = float(ens[i])
        abstain = conf < _B['abstain_threshold']
        out.update(technique=_B['technique_classes'][i],
                   technique_confidence=round(conf, 3),
                   abstain=abstain,
                   verdict=('uncertain / novel' if abstain else _B['technique_classes'][i]),
                   severity=('medium' if abstain else 'high'),
                   classifiers={_NAMES[k]: round(float(tprobs[k][i]), 3) for k in range(len(tprobs))},
                   ensemble_conf=round(conf, 3))
    else:
        out.update(technique=None, technique_confidence=None, abstain=False,
                   verdict='benign', severity='low',
                   classifiers={_NAMES[k]: round(1 - det[k], 3) for k in range(len(det))},
                   ensemble_conf=round(1 - dp, 3))
    return out

if __name__ == '__main__':
    import json
    for t in ['<img src=x onerror=alert(1)>', '<p>Hello, welcome to my page</p>',
              'javascript:alert(document.cookie)', '<a href="/wiki/Home">Home</a>']:
        r = predict(t)
        print(r['verdict'], '|', r.get('severity'), '| classifiers:', r['classifiers'])