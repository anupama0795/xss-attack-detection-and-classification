"""
repeat_runs.py — Comment #9: repeated runs with different seeds, report
mean ± std for both tasks. Uses the validated cv_core.run_cv().
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from cv_core import run_cv

corpus = pd.read_csv('data/processed/corpus.csv')
SEEDS = [42, 1, 7, 123, 2024]

def make_groups(raw_groups):
    return np.array([g if isinstance(g, str) and g else f'_uniq{i}'
                      for i, g in enumerate(raw_groups)])

def summarize(results, keys):
    for k in keys:
        vals = np.array([r[k] for r in results])
        print(f"  {k}: mean={vals.mean():.4f}  std={vals.std():.4f}  "
              f"min={vals.min():.4f}  max={vals.max():.4f}")

print("=" * 60)
print(f"DETECTION — {len(SEEDS)} seeds: {SEEDS}")
print("=" * 60)
payloads_d = corpus['payload'].astype(str).values
y_d = corpus['label'].values
groups_d = make_groups(corpus['fingerprint'].astype(str).values)

det_results = []
for s in SEEDS:
    r = run_cv(payloads_d, y_d, groups_d, corpus, seed=s,
               feature_groups=('lexical', 'obfuscation'), use_tfidf=True,
               use_feature_selection=False, class_weight_balanced=False,
               multiclass=False)
    print(f"  seed {s}: macro-F1={r['macro_f1']:.4f}  ROC-AUC={r['roc_auc']:.4f}")
    det_results.append(r)

print("\nDetection summary across seeds:")
summarize(det_results, ['macro_f1', 'roc_auc'])

print()
print("=" * 60)
print(f"TECHNIQUE CLASSIFICATION — {len(SEEDS)} seeds: {SEEDS}")
print("=" * 60)
c = corpus[(corpus['label'] == 1) & (corpus['primary_technique'] != 'other')].reset_index(drop=True)
classes = sorted(c['primary_technique'].unique())
cls2i = {k: i for i, k in enumerate(classes)}
y_t = c['primary_technique'].map(cls2i).values
payloads_t = c['payload'].astype(str).values
groups_t = make_groups(c['fingerprint'].astype(str).values)

tech_results = []
for s in SEEDS:
    r = run_cv(payloads_t, y_t, groups_t, c, seed=s,
               feature_groups=('lexical', 'obfuscation'), use_tfidf=True,
               use_feature_selection=False, class_weight_balanced=True,
               multiclass=True)
    print(f"  seed {s}: macro-F1={r['macro_f1']:.4f}  accuracy={r['accuracy']:.4f}")
    tech_results.append(r)

print("\nTechnique summary across seeds:")
summarize(tech_results, ['macro_f1', 'accuracy'])

print("\nDone. Use mean ± std in the paper's results tables (Sections V.A, V.B).")