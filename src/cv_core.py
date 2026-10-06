"""
cv_core.py — Shared, parameterized leakage-safe CV pipeline.

Single source of truth for GroupKFold + per-fold TF-IDF/scaler fitting +
three-model ensemble, used by:
  - train_detection.py / train_technique.py  (baseline results)
  - repeat_runs.py   (comment #9: multi-seed, mean ± std)
  - ablation.py      (comment #8: feature-group ablation)
  - feature selection toggle (comment #6: in-fold MI + importance pruning)

All fitting (TF-IDF, scaler, feature selection) happens on TRAIN ONLY inside
each fold — no step here ever sees test-fold data before scoring it.
"""
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from xgboost import XGBClassifier

from features import lexical_features, SAFE_PROFILE_COLS, make_ngram_vectorizer

MODEL_NAMES = ['XGBoost', 'RandomForest', 'SVM']


def build_dense_features(payloads, corpus_df, feature_groups=('lexical', 'obfuscation')):
    """
    feature_groups: subset of {'lexical', 'obfuscation'} to include in the
    dense feature table. TF-IDF is controlled separately via use_tfidf.
    """
    blocks = []
    if 'lexical' in feature_groups:
        lex = pd.DataFrame(lexical_features(p) for p in payloads)
        blocks.append(lex.reset_index(drop=True))
    if 'obfuscation' in feature_groups:
        safe_cols = [c for c in SAFE_PROFILE_COLS if c in corpus_df.columns]
        obf = corpus_df[safe_cols].astype(float).reset_index(drop=True)
        blocks.append(obf)
    if not blocks:
        return np.zeros((len(payloads), 0)), []
    dense_df = pd.concat(blocks, axis=1)
    dense_df = dense_df.replace([np.inf, -np.inf], 0).fillna(0)
    return dense_df.values, list(dense_df.columns)


def make_models(seed, class_weight_balanced=False):
    cw = 'balanced' if class_weight_balanced else None
    return {
        'XGBoost': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  subsample=0.9, colsample_bytree=0.9,
                                  eval_metric='logloss', n_jobs=-1, random_state=seed),
        'RandomForest': RandomForestClassifier(n_estimators=300, class_weight=cw,
                                                n_jobs=-1, random_state=seed),
        'SVM': CalibratedClassifierCV(LinearSVC(C=1.0, class_weight=cw, max_iter=20000), cv=3),
    }


def select_features_infold(dense_tr, y_tr, col_names, top_frac=0.7):
    """
    Comment #6: MI + model-importance based feature selection, fit on TRAIN
    ONLY. Combines two rankings (mutual information, XGBoost importance),
    averages their rank positions, keeps the top `top_frac` fraction of
    dense (engineered) features. Never touches TF-IDF columns.
    Returns the column INDICES (into dense_tr) to keep.
    """
    n_feats = dense_tr.shape[1]
    if n_feats == 0:
        return np.array([], dtype=int)

    mi = mutual_info_classif(dense_tr, y_tr, random_state=0)
    tmp_clf = XGBClassifier(n_estimators=150, max_depth=4, n_jobs=-1,
                            eval_metric='logloss', random_state=0)
    tmp_clf.fit(dense_tr, y_tr)
    importance = tmp_clf.feature_importances_

    mi_rank = pd.Series(mi).rank(ascending=False)
    imp_rank = pd.Series(importance).rank(ascending=False)
    combined_rank = (mi_rank + imp_rank) / 2.0

    k = max(1, int(np.ceil(n_feats * top_frac)))
    keep_idx = combined_rank.nsmallest(k).index.values
    return np.sort(keep_idx)


def run_cv(payloads, y, groups, corpus_df, seed=42, n_splits=5,
           feature_groups=('lexical', 'obfuscation'), use_tfidf=True,
           use_feature_selection=False, class_weight_balanced=False,
           multiclass=False):
    """
    Runs one full leakage-safe CV pass. Returns a dict with per-model and
    ensemble out-of-fold predictions/scores.

    multiclass=False -> binary detection (uses predict_proba[:,1], ROC-AUC)
    multiclass=True  -> technique classification (uses full predict_proba,
                         no ROC-AUC, macro-F1/accuracy only)
    """
    dense, dense_cols = build_dense_features(payloads, corpus_df, feature_groups)
    n = len(y)
    n_classes = len(np.unique(y)) if multiclass else 2

    if multiclass:
        oof = {m: np.zeros((n, n_classes)) for m in MODEL_NAMES}
    else:
        oof = {m: np.zeros(n) for m in MODEL_NAMES}

    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(payloads, y, groups):
        parts_tr, parts_te = [], []

        if use_tfidf:
            vec = make_ngram_vectorizer()
            parts_tr.append(vec.fit_transform(payloads[tr]))
            parts_te.append(vec.transform(payloads[te]))

        if dense.shape[1] > 0:
            dense_tr, dense_te = dense[tr], dense[te]
            if use_feature_selection:
                keep_idx = select_features_infold(dense_tr, y[tr], dense_cols)
                dense_tr, dense_te = dense_tr[:, keep_idx], dense_te[:, keep_idx]
            sc = StandardScaler().fit(dense_tr)
            parts_tr.append(csr_matrix(sc.transform(dense_tr)))
            parts_te.append(csr_matrix(sc.transform(dense_te)))

        Xtr = hstack(parts_tr).tocsr() if len(parts_tr) > 1 else parts_tr[0]
        Xte = hstack(parts_te).tocsr() if len(parts_te) > 1 else parts_te[0]

        for name, clf in make_models(seed, class_weight_balanced).items():
            clf.fit(Xtr, y[tr])
            if multiclass:
                oof[name][te] = clf.predict_proba(Xte)
            else:
                oof[name][te] = clf.predict_proba(Xte)[:, 1]

    if multiclass:
        ens = np.mean([oof[m] for m in MODEL_NAMES], axis=0)
        pred = ens.argmax(1)
        result = {'macro_f1': f1_score(y, pred, average='macro'),
                  'accuracy': accuracy_score(y, pred)}
        for name in MODEL_NAMES:
            p = oof[name].argmax(1)
            result[f'{name}_macro_f1'] = f1_score(y, p, average='macro')
            result[f'{name}_accuracy'] = accuracy_score(y, p)
    else:
        ens = np.mean([oof[m] for m in MODEL_NAMES], axis=0)
        pred = (ens >= 0.5).astype(int)
        result = {'macro_f1': f1_score(y, pred, average='macro'),
                  'roc_auc': roc_auc_score(y, ens)}
        for name in MODEL_NAMES:
            p = (oof[name] >= 0.5).astype(int)
            result[f'{name}_macro_f1'] = f1_score(y, p, average='macro')
            result[f'{name}_roc_auc'] = roc_auc_score(y, oof[name])

    return result