"""
validate_cv_core.py — Sanity check: does cv_core.run_cv() reproduce the
known-good baseline numbers from train_detection.py / train_technique.py?

Run once after creating cv_core.py, BEFORE using it for #6/#8/#9 experiments.
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from cv_core import run_cv

corpus = pd.read_csv('data/processed/corpus.csv')

def make_groups(raw_groups):
    return np.array([g if isinstance(g, str) and g else f'_uniq{i}'
                      for i, g in enumerate(raw_groups)])

print("=" * 60)
print("VALIDATING: Detection task (binary)")
print("=" * 60)
payloads_d = corpus['payload'].astype(str).values
y_d = corpus['label'].values
groups_d = make_groups(corpus['fingerprint'].astype(str).values)

result_d = run_cv(payloads_d, y_d, groups_d, corpus, seed=42,
                   feature_groups=('lexical', 'obfuscation'),
                   use_tfidf=True, use_feature_selection=False,
                   class_weight_balanced=False, multiclass=False)

print(f"Ensemble macro-F1 = {result_d['macro_f1']:.4f}  (expect ~0.9936)")
print(f"Ensemble ROC-AUC  = {result_d['roc_auc']:.4f}  (expect ~0.9999)")
for name in ['XGBoost', 'RandomForest', 'SVM']:
    print(f"  {name}: macro-F1={result_d[f'{name}_macro_f1']:.4f}  ROC-AUC={result_d[f'{name}_roc_auc']:.4f}")

print()
print("=" * 60)
print("VALIDATING: Technique classification task (5-class)")
print("=" * 60)
c = corpus[(corpus['label'] == 1) & (corpus['primary_technique'] != 'other')].reset_index(drop=True)
classes = sorted(c['primary_technique'].unique())
cls2i = {k: i for i, k in enumerate(classes)}
y_t = c['primary_technique'].map(cls2i).values
payloads_t = c['payload'].astype(str).values
groups_t = make_groups(c['fingerprint'].astype(str).values)

result_t = run_cv(payloads_t, y_t, groups_t, c, seed=42,
                   feature_groups=('lexical', 'obfuscation'),
                   use_tfidf=True, use_feature_selection=False,
                   class_weight_balanced=True, multiclass=True)

print(f"Ensemble macro-F1 = {result_t['macro_f1']:.4f}  (expect ~0.9632, from last run)")
print(f"Ensemble accuracy = {result_t['accuracy']:.4f}  (expect ~0.9751, from last run)")
for name in ['XGBoost', 'RandomForest', 'SVM']:
    print(f"  {name}: macro-F1={result_t[f'{name}_macro_f1']:.4f}  accuracy={result_t[f'{name}_accuracy']:.4f}")

print()
print("If these numbers are close to the 'expect' values (small differences from")
print("randomness in SVM calibration folds are normal), cv_core.py is validated")
print("and safe to use for the #6/#8/#9 experiments.")