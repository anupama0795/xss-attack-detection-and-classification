"""
confound_check.py - robustness test for the evasion-effectiveness finding.

Question: do benign-mimicking encodings (url_encoding, html_entity, comment_insertion)
drop the model's confidence BECAUSE of the encoding, or merely because of the
technique that tends to carry them?

Test A (confound): hold technique FIXED and compare confidence with vs without the
encoding. If the drop persists inside single techniques, the encoding is the cause.
Test B (mechanism): show those encodings are common in the BENIGN corpus, which is
why the model can't treat them as malicious signals.

Run with different seeds to check stability:
    python src/confound_check.py 1
    python src/confound_check.py 2
    python src/confound_check.py 3
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'src')
from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = int(sys.argv[1]) if len(sys.argv)>1 else 42
TARGETS = ['enc_url_encoding','enc_html_entity','enc_comment_insertion']

c = pd.read_csv('data/processed/corpus.csv')

# ---- Test B: benign prevalence of the target encodings (no model) ----
ben = c[c['label']==0]
print(f"\n[Test B] MECHANISM - how often these encodings appear in BENIGN data (n={len(ben)}):")
for e in TARGETS:
    print(f"   {e.replace('enc_',''):18s} {ben[e].mean()*100:5.1f}% of benign")
print("   (high % => the model can't use these as a malicious signal => they evade)")

# ---- malicious: OOF confidence via CV ----
m = c[(c['label']==1)&(c['primary_technique']!='other')].reset_index(drop=True)
classes=sorted(m['primary_technique'].unique()); y=m['primary_technique'].map({k:i for i,k in enumerate(classes)}).values
payloads=m['payload'].astype(str).values
groups=np.array([g if isinstance(g,str) and g else f'_u{i}' for i,g in enumerate(m['fingerprint'])])
lex=pd.DataFrame(lexical_features(p) for p in payloads)
safe=[x for x in SAFE_PROFILE_COLS if x in m.columns]
dense=pd.concat([lex,m[safe].astype(float)],axis=1).replace([np.inf,-np.inf],0).fillna(0).values

gkf=GroupKFold(5); conf=np.zeros(len(y)); pred=np.zeros(len(y),int)
for tr,te in gkf.split(payloads,y,groups):
    vec=make_ngram_vectorizer(); sc=StandardScaler().fit(dense[tr])
    Xtr=hstack([vec.fit_transform(payloads[tr]),csr_matrix(sc.transform(dense[tr]))]).tocsr()
    Xte=hstack([vec.transform(payloads[te]),csr_matrix(sc.transform(dense[te]))]).tocsr()
    proba=np.zeros((len(te),len(classes)))
    for clf in [XGBClassifier(n_estimators=250,max_depth=6,learning_rate=0.1,n_jobs=-1,random_state=SEED),
                RandomForestClassifier(n_estimators=250,class_weight='balanced',n_jobs=-1,random_state=SEED)]:
        clf.fit(Xtr,y[tr]); proba+=clf.predict_proba(Xte)
    proba/=2; conf[te]=proba.max(1); pred[te]=proba.argmax(1)
m['conf']=conf; m['correct']=(pred==y).astype(int)

print(f"\n[Test A] CONFOUND CONTROL (seed={SEED}) - confidence drop WITHIN each technique:")
print("  if 'drop' stays positive across techniques, the ENCODING (not the technique) is the cause\n")
for e in TARGETS:
    print(f"  -- {e.replace('enc_','')} --")
    print(f"     {'technique':22s} {'n_with':>6s} {'conf_with':>10s} {'conf_without':>13s} {'drop':>7s}")
    for t in classes:
        sub=m[m['primary_technique']==t]
        w=sub[sub[e]==True]; wo=sub[sub[e]==False]
        if len(w)<8: continue
        drop=wo['conf'].mean()-w['conf'].mean()
        print(f"     {t:22s} {len(w):6d} {w['conf'].mean():10.3f} {wo['conf'].mean():13.3f} {drop:+7.3f}")
    print()