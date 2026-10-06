"""
train_technique.py — Phase 3: 5-class XSS technique classification (malicious only).
Now reports individual XGBoost/RandomForest/SVM results before the ensemble.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'src')
from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from xgboost import XGBClassifier

c = pd.read_csv('data/processed/corpus.csv')
c = c[(c['label']==1) & (c['primary_technique']!='other')].reset_index(drop=True)
classes = sorted(c['primary_technique'].unique())
cls2i = {k:i for i,k in enumerate(classes)}
y = c['primary_technique'].map(cls2i).values
payloads = c['payload'].astype(str).values
groups = np.array([g if isinstance(g,str) and g else f'_u{i}' for i,g in enumerate(c['fingerprint'])])
lex = pd.DataFrame(lexical_features(p) for p in payloads)
safe=[x for x in SAFE_PROFILE_COLS if x in c.columns]
dense = pd.concat([lex, c[safe].astype(float)],axis=1).replace([np.inf,-np.inf],0).fillna(0).values
is_obf = c['is_obfuscated'].astype(bool).values
print("samples:", len(y), "| classes:", classes)

def models():
    return {
        'XGBoost': XGBClassifier(n_estimators=300,max_depth=6,learning_rate=0.1,subsample=0.9,
                                 colsample_bytree=0.9,n_jobs=-1,random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=300,class_weight='balanced',
                                               n_jobs=-1,random_state=42),
        'SVM': CalibratedClassifierCV(LinearSVC(C=1.0,class_weight='balanced',max_iter=5000),cv=3),
    }

gkf=GroupKFold(n_splits=5)
model_names = ['XGBoost','RandomForest','SVM']
oof_proba_by_model = {m: np.zeros((len(y),len(classes))) for m in model_names}

for fold,(tr,te) in enumerate(gkf.split(payloads,y,groups),1):
    vec=make_ngram_vectorizer()
    sc=StandardScaler().fit(dense[tr])
    Xtr=hstack([vec.fit_transform(payloads[tr]),csr_matrix(sc.transform(dense[tr]))]).tocsr()
    Xte=hstack([vec.transform(payloads[te]),csr_matrix(sc.transform(dense[te]))]).tocsr()
    for name, clf in models().items():
        clf.fit(Xtr, y[tr])
        oof_proba_by_model[name][te] = clf.predict_proba(Xte)
    print(f"  fold {fold} done")

print("\n=== INDIVIDUAL MODEL RESULTS (technique classification, out-of-fold) ===")
for name in model_names:
    pred = oof_proba_by_model[name].argmax(1)
    print(f"\n--- {name} ---")
    print(f"macro-F1 = {f1_score(y,pred,average='macro'):.4f} | accuracy = {accuracy_score(y,pred):.4f}")

ens_proba = np.mean([oof_proba_by_model[m] for m in model_names], axis=0)
pred = ens_proba.argmax(1)
print("\n=== ENSEMBLE (soft vote) ===")
print(f"macro-F1 = {f1_score(y,pred,average='macro'):.4f} | accuracy = {accuracy_score(y,pred):.4f}")
print(classification_report(y,pred,target_names=classes,digits=4))
print("Confusion matrix [rows=true]:")
print(pd.DataFrame(confusion_matrix(y,pred),index=classes,columns=classes).to_string())

print("\n=== OBFUSCATION ROBUSTNESS ===")
print(f"  accuracy on CLEAN payloads:      {accuracy_score(y[~is_obf],pred[~is_obf]):.4f}  (n={(~is_obf).sum()})")
print(f"  accuracy on OBFUSCATED payloads: {accuracy_score(y[is_obf],pred[is_obf]):.4f}  (n={is_obf.sum()})")

np.save('data/processed/oof_technique_proba.npy', ens_proba)
np.save('data/processed/technique_y.npy', y)
print("\nsaved technique OOF probabilities + labels.")