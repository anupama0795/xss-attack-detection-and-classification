"""
uncertainty.py - Phase 4: uncertainty-aware classification.
  A) Risk-coverage: abstain on low-confidence predictions; show accuracy rises.
  B) Leave-one-technique-out (LOTO) novelty: hide a whole class in training,
     test whether held-out 'novel' samples get lower confidence than known ones
     (open-set detection via max-softmax). Report AUROC (novel vs known).
  C) Tie-in: confidence on evasive encodings (html_entity/url_encoding) vs rest.
Run:  python src/uncertainty.py 1
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'src')
from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from xgboost import XGBClassifier

SEED=int(sys.argv[1]) if len(sys.argv)>1 else 42

c=pd.read_csv('data/processed/corpus.csv')
m=c[(c['label']==1)&(c['primary_technique']!='other')].reset_index(drop=True)
classes=sorted(m['primary_technique'].unique()); cls2i={k:i for i,k in enumerate(classes)}
payloads=m['payload'].astype(str).values
groups=np.array([g if isinstance(g,str) and g else f'_u{i}' for i,g in enumerate(m['fingerprint'])])
safe=[x for x in SAFE_PROFILE_COLS if x in m.columns]
def densify(df): 
    lex=pd.DataFrame(lexical_features(p) for p in df['payload'].astype(str))
    return pd.concat([lex,df[safe].astype(float).reset_index(drop=True)],axis=1).replace([np.inf,-np.inf],0).fillna(0).values
dense=densify(m)

def fit_transform(tr_pay,tr_dense,*others):
    vec=make_ngram_vectorizer(); sc=StandardScaler().fit(tr_dense)
    Xtr=hstack([vec.fit_transform(tr_pay),csr_matrix(sc.transform(tr_dense))]).tocsr()
    outs=[]
    for pay,dn in others:
        outs.append(hstack([vec.transform(pay),csr_matrix(sc.transform(dn))]).tocsr())
    return (Xtr,*outs)

def ens(nclass,seed):
    return [XGBClassifier(n_estimators=250,max_depth=6,learning_rate=0.1,n_jobs=-1,random_state=seed),
            RandomForestClassifier(n_estimators=250,class_weight='balanced',n_jobs=-1,random_state=seed)]

# ---------- A) risk-coverage (5-class OOF confidence) ----------
y=m['primary_technique'].map(cls2i).values
gkf=GroupKFold(5); conf=np.zeros(len(y)); correct=np.zeros(len(y))
for tr,te in gkf.split(payloads,y,groups):
    Xtr,Xte=fit_transform(payloads[tr],dense[tr],(payloads[te],dense[te]))
    proba=np.zeros((len(te),len(classes)))
    for clf in ens(len(classes),SEED): clf.fit(Xtr,y[tr]); proba+=clf.predict_proba(Xte)
    proba/=2; conf[te]=proba.max(1); correct[te]=(proba.argmax(1)==y[te])
order=np.argsort(-conf)
print(f"\n[A] RISK-COVERAGE (seed={SEED}) - abstain on least-confident, accuracy on the rest:")
print(f"   {'coverage':>9s} {'accuracy':>10s} {'abstained':>11s}")
for cov in [1.0,0.95,0.9,0.8,0.7,0.6,0.5]:
    k=int(len(order)*cov); idx=order[:k]
    print(f"   {cov*100:7.0f}%  {correct[idx].mean()*100:8.2f}%  {len(order)-k:9d}")

# ---------- B) leave-one-technique-out novelty ----------
print(f"\n[B] LEAVE-ONE-TECHNIQUE-OUT NOVELTY - can the model flag an unseen class?")
print(f"   held-out (novel) class    AUROC(novel vs known)   mean_conf_known  mean_conf_novel")
gss=GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=SEED)
for T in classes:
    known=m[m['primary_technique']!=T].reset_index(drop=True)
    novel=m[m['primary_technique']==T].reset_index(drop=True)
    kcl=sorted(known['primary_technique'].unique()); k2i={k:i for i,k in enumerate(kcl)}
    yk=known['primary_technique'].map(k2i).values
    kg=np.array([g if isinstance(g,str) and g else f'_u{i}' for i,g in enumerate(known['fingerprint'])])
    tr,va=next(gss.split(known['payload'].values,yk,kg))
    kd=densify(known); nd=densify(novel)
    Xtr,Xva,Xnov=fit_transform(known['payload'].values[tr],kd[tr],
                               (known['payload'].values[va],kd[va]),
                               (novel['payload'].values,nd))
    proba_va=np.zeros((Xva.shape[0],len(kcl))); proba_nov=np.zeros((Xnov.shape[0],len(kcl)))
    for clf in ens(len(kcl),SEED):
        clf.fit(Xtr,yk[tr]); proba_va+=clf.predict_proba(Xva); proba_nov+=clf.predict_proba(Xnov)
    cva=(proba_va/2).max(1); cnov=(proba_nov/2).max(1)
    # OOD score = 1 - maxsoftmax; label novel=1, known=0
    ylab=np.r_[np.zeros(len(cva)),np.ones(len(cnov))]; score=np.r_[1-cva,1-cnov]
    auroc=roc_auc_score(ylab,score)
    print(f"   {T:22s}    {auroc:6.3f}                  {cva.mean():6.3f}          {cnov.mean():6.3f}")

# ---------- C) tie-in: evasive encodings get low confidence ----------
m=m.copy(); m['conf']=conf
print(f"\n[C] ABSTENTION CATCHES EVASIVE ENCODINGS - mean confidence:")
for e in ['enc_html_entity','enc_url_encoding']:
    print(f"   {e.replace('enc_',''):14s} present={m[m[e]==True]['conf'].mean():.3f}   absent={m[m[e]==False]['conf'].mean():.3f}")