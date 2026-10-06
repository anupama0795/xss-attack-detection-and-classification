"""
train_save.py - fit the FINAL deployable model on the full corpus and save it.
This is the model the web app loads. (Cross-validation scripts were for honest
metrics; this fits one model on all data for deployment.)

Run once:  python src/train_save.py   ->  creates models/xss_model.joblib
"""
import sys, numpy as np, pandas as pd, joblib
sys.path.insert(0,'src')
from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

c = pd.read_csv('data/processed/corpus.csv')
payloads = c['payload'].astype(str).values
safe = [x for x in SAFE_PROFILE_COLS if x in c.columns]
lex = pd.DataFrame(lexical_features(p) for p in payloads)
dense_cols = list(lex.columns) + safe
dense = pd.concat([lex, c[safe].astype(float).reset_index(drop=True)], axis=1)[dense_cols]
dense = dense.replace([np.inf,-np.inf],0).fillna(0).values

# one shared vectorizer + scaler fit on all payloads
vec = make_ngram_vectorizer(); Xng = vec.fit_transform(payloads)
scaler = StandardScaler().fit(dense)
X = hstack([Xng, csr_matrix(scaler.transform(dense))]).tocsr()

def make_ens(seed=42):
    return [XGBClassifier(n_estimators=300,max_depth=6,learning_rate=0.1,subsample=0.9,
                          colsample_bytree=0.9,n_jobs=-1,random_state=seed),
            RandomForestClassifier(n_estimators=300,class_weight='balanced',n_jobs=-1,random_state=seed),
            CalibratedClassifierCV(LinearSVC(C=1.0,class_weight='balanced',max_iter=5000),cv=3)]

# detection (malicious vs benign) on ALL rows
yd = c['label'].values
detect = make_ens(); [clf.fit(X, yd) for clf in detect]
print("detection model fitted")

# technique (5 classes) on malicious-only rows (exclude 'other')
mask = (c['label']==1) & (c['primary_technique']!='other')
classes = sorted(c.loc[mask,'primary_technique'].unique()); cls2i={k:i for i,k in enumerate(classes)}
yt = c.loc[mask,'primary_technique'].map(cls2i).values
Xt = X[mask.values]
technique = make_ens(); [clf.fit(Xt, yt) for clf in technique]
print("technique model fitted; classes:", classes)

bundle = dict(vectorizer=vec, scaler=scaler, dense_cols=dense_cols,
              detect_models=detect, technique_models=technique,
              technique_classes=classes, abstain_threshold=0.60)
joblib.dump(bundle, 'models/xss_model.joblib')
print("saved -> models/xss_model.joblib")