"""
train_detection.py — Phase 3: binary XSS detection (malicious vs benign).

Honest evaluation:
  * GroupKFold on structural fingerprint (no family spans train+test)
  * char n-gram TF-IDF fit on TRAIN ONLY inside each fold (no vocab leakage)
  * lexical/obfuscation features scaled with scaler fit on train only
  * out-of-fold predictions aggregated -> metrics computed once on all OOF preds
Reports each base learner AND the soft-voting ensemble.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, f1_score)
from xgboost import XGBClassifier

corpus = pd.read_csv('data/processed/corpus.csv')
payloads = corpus['payload'].astype(str).values
groups   = corpus['fingerprint'].astype(str).values
y        = corpus['label'].values

groups = np.array([g if isinstance(g,str) and g else f'_uniq{i}' for i,g in enumerate(groups)])

lex = pd.DataFrame(lexical_features(p) for p in payloads)
safe = [c for c in SAFE_PROFILE_COLS if c in corpus.columns]
dense = pd.concat([lex, corpus[safe].astype(float).reset_index(drop=True)], axis=1)
dense = dense.replace([np.inf,-np.inf], 0).fillna(0).values

def models():
    return {
        'XGBoost': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 subsample=0.9, colsample_bytree=0.9, eval_metric='logloss',
                                 n_jobs=-1, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
        'SVM': CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000), cv=3),
    }

gkf = GroupKFold(n_splits=5)
oof = {m: np.zeros(len(y)) for m in ['XGBoost','RandomForest','SVM']}

for fold,(tr,te) in enumerate(gkf.split(payloads, y, groups),1):
    vec = make_ngram_vectorizer()
    Xtr_ng = vec.fit_transform(payloads[tr]);  Xte_ng = vec.transform(payloads[te])
    sc = StandardScaler().fit(dense[tr])
    Xtr = hstack([Xtr_ng, csr_matrix(sc.transform(dense[tr]))]).tocsr()
    Xte = hstack([Xte_ng, csr_matrix(sc.transform(dense[te]))]).tocsr()
    for name,clf in models().items():
        clf.fit(Xtr, y[tr])
        oof[name][te] = clf.predict_proba(Xte)[:,1]
    print(f"  fold {fold} done  (train {len(tr)}, test {len(te)})")

ens = np.mean([oof[m] for m in oof], axis=0)
print("\n=== DETECTION RESULTS (out-of-fold, GroupKFold) ===")
for name in ['XGBoost','RandomForest','SVM']:
    pred = (oof[name] >= 0.5).astype(int)
    print(f"\n--- {name} ---  ROC-AUC={roc_auc_score(y,oof[name]):.4f}  macroF1={f1_score(y,pred,average='macro'):.4f}")
pred_e = (ens >= 0.5).astype(int)
print(f"\n=== ENSEMBLE (soft vote) ===  ROC-AUC={roc_auc_score(y,ens):.4f}  macroF1={f1_score(y,pred_e,average='macro'):.4f}")
print(classification_report(y, pred_e, target_names=['benign','malicious'], digits=4))
print("Confusion matrix [rows=true, cols=pred] (benign,malicious):")
print(confusion_matrix(y, pred_e))

np.save('data/processed/oof_detection.npy', ens)
print("\nsaved out-of-fold ensemble scores.")