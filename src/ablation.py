"""
ablation.py — Comments #6 and #8 together.

#8 Feature ablation: drop each feature group (lexical / obfuscation-profile /
   TF-IDF) one at a time, measure the macro-F1 impact vs. the full feature set.

#6 Feature selection: with the full feature set, compare
   use_feature_selection=False vs True (in-fold MI + XGBoost-importance
   pruning, implemented in cv_core.select_features_infold) to see whether it
   actually helps. This gives real evidence for the paper instead of a guess:
   if selection doesn't help (or hurts), the honest move is to amend the
   paper's claim rather than keep an unhelpful step.

Uses the validated cv_core.run_cv(). Single seed (42) throughout, since the
point here is relative comparison between configurations, not variance
(that's already covered by comment #9 / repeat_runs.py).
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from cv_core import run_cv

corpus = pd.read_csv('data/processed/corpus.csv')
SEED = 42

def make_groups(raw_groups):
    return np.array([g if isinstance(g, str) and g else f'_uniq{i}'
                      for i, g in enumerate(raw_groups)])

# ---- prepare both tasks' data once ----
payloads_d = corpus['payload'].astype(str).values
y_d = corpus['label'].values
groups_d = make_groups(corpus['fingerprint'].astype(str).values)

c = corpus[(corpus['label'] == 1) & (corpus['primary_technique'] != 'other')].reset_index(drop=True)
classes = sorted(c['primary_technique'].unique())
cls2i = {k: i for i, k in enumerate(classes)}
y_t = c['primary_technique'].map(cls2i).values
payloads_t = c['payload'].astype(str).values
groups_t = make_groups(c['fingerprint'].astype(str).values)

def run_detect(feature_groups, use_tfidf, use_fs):
    return run_cv(payloads_d, y_d, groups_d, corpus, seed=SEED,
                  feature_groups=feature_groups, use_tfidf=use_tfidf,
                  use_feature_selection=use_fs, class_weight_balanced=False,
                  multiclass=False)

def run_technique(feature_groups, use_tfidf, use_fs):
    return run_cv(payloads_t, y_t, groups_t, c, seed=SEED,
                  feature_groups=feature_groups, use_tfidf=use_tfidf,
                  use_feature_selection=use_fs, class_weight_balanced=True,
                  multiclass=True)

# =========================================================================
# PART 1 — Comment #8: Feature ablation
# =========================================================================
print("=" * 70)
print("PART 1 — FEATURE ABLATION (comment #8)")
print("=" * 70)

ablation_configs = [
    ("Full (lexical + obfuscation + TF-IDF)", ('lexical', 'obfuscation'), True),
    ("Drop lexical (obfuscation + TF-IDF only)", ('obfuscation',), True),
    ("Drop obfuscation-profile (lexical + TF-IDF only)", ('lexical',), True),
    ("Drop TF-IDF (lexical + obfuscation only)", ('lexical', 'obfuscation'), False),
    ("Lexical only", ('lexical',), False),
    ("Obfuscation-profile only", ('obfuscation',), False),
    ("TF-IDF only", (), True),
]

print("\n--- DETECTION TASK ---")
baseline_d = None
detect_rows = []
for label, fg, use_tfidf in ablation_configs:
    r = run_detect(fg, use_tfidf, use_fs=False)
    if baseline_d is None:
        baseline_d = r['macro_f1']
    delta = r['macro_f1'] - baseline_d
    print(f"  {label:48s} macro-F1={r['macro_f1']:.4f}  ROC-AUC={r['roc_auc']:.4f}  "
          f"(delta vs full: {delta:+.4f})")
    detect_rows.append((label, r['macro_f1'], r['roc_auc'], delta))

print("\n--- TECHNIQUE CLASSIFICATION TASK ---")
baseline_t = None
technique_rows = []
for label, fg, use_tfidf in ablation_configs:
    r = run_technique(fg, use_tfidf, use_fs=False)
    if baseline_t is None:
        baseline_t = r['macro_f1']
    delta = r['macro_f1'] - baseline_t
    print(f"  {label:48s} macro-F1={r['macro_f1']:.4f}  accuracy={r['accuracy']:.4f}  "
          f"(delta vs full: {delta:+.4f})")
    technique_rows.append((label, r['macro_f1'], r['accuracy'], delta))

# =========================================================================
# PART 2 — Comment #6: Does in-fold feature selection help?
# =========================================================================
print()
print("=" * 70)
print("PART 2 — FEATURE SELECTION IMPACT (comment #6)")
print("=" * 70)
print("Comparing full feature set WITHOUT vs WITH in-fold MI+importance")
print("selection (top 70% of dense features kept, TF-IDF untouched).\n")

print("--- DETECTION TASK ---")
r_no_fs = run_detect(('lexical', 'obfuscation'), True, use_fs=False)
r_fs    = run_detect(('lexical', 'obfuscation'), True, use_fs=True)
print(f"  No selection: macro-F1={r_no_fs['macro_f1']:.4f}  ROC-AUC={r_no_fs['roc_auc']:.4f}")
print(f"  With selection: macro-F1={r_fs['macro_f1']:.4f}  ROC-AUC={r_fs['roc_auc']:.4f}")
print(f"  Delta: {r_fs['macro_f1'] - r_no_fs['macro_f1']:+.4f} macro-F1")

print("\n--- TECHNIQUE CLASSIFICATION TASK ---")
rt_no_fs = run_technique(('lexical', 'obfuscation'), True, use_fs=False)
rt_fs    = run_technique(('lexical', 'obfuscation'), True, use_fs=True)
print(f"  No selection: macro-F1={rt_no_fs['macro_f1']:.4f}  accuracy={rt_no_fs['accuracy']:.4f}")
print(f"  With selection: macro-F1={rt_fs['macro_f1']:.4f}  accuracy={rt_fs['accuracy']:.4f}")
print(f"  Delta: {rt_fs['macro_f1'] - rt_no_fs['macro_f1']:+.4f} macro-F1")

print()
print("=" * 70)
print("INTERPRETATION GUIDE")
print("=" * 70)
print("""
For #8 (ablation): the feature group causing the LARGEST negative delta when
dropped is the most important group. If TF-IDF alone comes close to the full
model, that suggests discovered character n-grams carry most of the signal;
if dropping obfuscation-profile hurts most on the technique task, that
supports the paper's obfuscation-robustness narrative.

For #6 (selection): if 'With selection' is close to or better than
'No selection', keep/implement selection and describe it accurately in the
paper. If 'With selection' is clearly WORSE, the honest move is to amend
Section III.C to remove the feature-selection claim rather than keep a step
that hurts performance -- do NOT keep a selection step in the final pipeline
just because the paper describes one; report what actually helps.
""")