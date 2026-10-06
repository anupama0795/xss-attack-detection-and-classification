"""
apply_fingerprint.py - re-deduplicate corpus.csv with the tighter (keyword-swap)
fingerprint. Run from the project root:

    python src/apply_fingerprint.py

IMPORTANT: this does NOT add, change, or create any labels. It only:
  (1) recomputes the 'fingerprint' grouping key for each existing row, and
  (2) removes duplicate rows that share a fingerprint.
All label columns (primary_technique, label, ...) are left exactly as they are.
Nothing is fetched or generated. A backup is saved first. Self-contained: no imports
from labeler.py, so no labeling code runs.
"""
import re, shutil
import pandas as pd

SRC    = 'data/processed/corpus.csv'
BACKUP = 'data/processed/corpus_before_tighten.csv'

def fingerprint(p):
    """Structural family key for grouping near-duplicate twins. NOT a label."""
    f = str(p).lower()
    f = re.sub(r'\d+', 'N', f)                                       # alert(1)/alert(742) -> same
    f = re.sub(r'\b(alert|prompt|confirm|eval|print)\b', 'SINK', f)  # alert/prompt/confirm -> same
    f = re.sub(r'\bon[a-z]{2,}(\s*=)', r'ONEVT\1', f)                # onerror/onload/onfocus -> same
    f = re.sub(r'<\s*image\b', '<img', f)                            # image/img -> same
    f = re.sub(r'\s+', '', f)
    return f.replace('"', '').replace("'", '').replace('`', '')

c = pd.read_csv(SRC)
before = len(c)
shutil.copy(SRC, BACKUP)

c['fingerprint'] = c['payload'].astype(str).map(fingerprint)        # recompute grouping key only
c['_plen'] = c['payload'].astype(str).str.len()
c = (c.sort_values('_plen', ascending=False)
       .drop_duplicates('fingerprint')                              # drop duplicate rows only
       .drop(columns='_plen')
       .reset_index(drop=True))

c.to_csv(SRC, index=False)
print(f"before: {before} families")
print(f"after : {len(c)} families  (removed {before - len(c)} keyword-swap duplicate rows)")
print(f"benign/malicious: {(c['label']==0).sum()} / {(c['label']==1).sum()}")
print("labels unchanged. backup saved to", BACKUP)
print("\nNow re-run:  python src/train_detection.py   then   python src/train_technique.py")