"""
relabel_technique.py — fixes the whitespace-splitting evasion blind spot
found during manual validation (comment #3): RE_URI_PROTO required
"javascript"/"vbscript" as one contiguous substring, so payloads using
whitespace (tabs, newlines -- often from decoded &Tab;/&NewLine; HTML
entities) between letters evaded the uri_protocol rule and fell through to
another technique instead (confirmed by check_whitespace_evasion.py: 14
payloads hit the pattern, 8/2494 were actually mislabeled because of it).

This script:
  1. Defines the FIXED regex (tolerates whitespace/control chars between
     any two letters of "javascript"/"vbscript").
  2. Re-runs the technique rules on every existing payload in corpus.csv
     using the fixed regex.
  3. Overwrites ONLY the technique-related columns (primary_technique,
     tech_*, multi_technique) -- leaves label (malicious/benign),
     fingerprint, and the obfuscation-profile columns untouched, since
     those don't depend on this regex at all.
  4. Saves a backup first, same convention as apply_fingerprint.py.
  5. Reports exactly how many rows changed and how.

IMPORTANT: after running this, re-run train_technique.py FIRST (fast) to
see how much the headline numbers actually move before re-running
everything else -- with only 8/2494 rows affected, the change is likely
within noise, but confirm before spending the time on a full re-run of
every technique-task experiment (repeat_runs, ablation,
feature_selection_sweep, uncertainty, confound_check, circularity_check,
ensemble_consistency, abstention_analysis, paired_obfuscation_test,
train_save + feature_importance).

Run:  python src/relabel_technique.py
"""
import re
import shutil
import sys

import pandas as pd

sys.path.insert(0, 'src')
from labeler import (decode_payload, _norm_for_technique, RE_SCRIPT, RE_EVENT,
                      RE_EVENT_JUNK, DANGEROUS_EL, DANGEROUS_ATTR, RE_HTML_TAG,
                      RE_JS_EXEC, TECHNIQUE_PRECEDENCE)

SRC = 'data/processed/corpus.csv'
BACKUP = 'data/processed/corpus_before_relabel_fix.csv'

# ---- THE FIX: whitespace/control-char tolerant javascript:/vbscript: ----
# Original RE_URI_PROTO required "javascript"/"vbscript" as one contiguous
# substring. This tolerates any run of whitespace or control characters
# (the &Tab;/&NewLine; HTML entities decode to these) between each letter.
WS = r'[\s\x00-\x1f]*'
JS_SPACED = WS.join(list('javascript'))
VB_SPACED = WS.join(list('vbscript'))
RE_URI_PROTO_FIXED = re.compile(
    rf'({JS_SPACED}|{VB_SPACED}){WS}:|data\s*:\s*text/html', re.I
)


def technique_flags_fixed(eff):
    """Identical to labeler.technique_flags(), except uri_protocol uses the
    fixed, whitespace-tolerant regex instead of the original RE_URI_PROTO."""
    t = _norm_for_technique(eff)
    has_script = bool(RE_SCRIPT.search(t))
    has_event = bool(RE_EVENT.search(t) or RE_EVENT_JUNK.search(t))
    has_uri = bool(RE_URI_PROTO_FIXED.search(t))
    has_tag = bool(RE_HTML_TAG.search(t))
    dangerous = bool(DANGEROUS_EL.search(t) or DANGEROUS_ATTR.search(t))
    has_js = bool(RE_JS_EXEC.search(t))
    return {
        'script_based': has_script,
        'event_handler': has_event,
        'uri_protocol': has_uri,
        'markup_injection': has_tag and dangerous and not (has_script or has_event or has_uri),
        'js_context_injection': has_js and not has_tag and not (has_script or has_event or has_uri),
    }, has_tag


def primary_technique_fixed(flags):
    for t in TECHNIQUE_PRECEDENCE:
        if flags[t]:
            return t
    return 'other'


def main():
    print("Loading corpus and backing up ...")
    c = pd.read_csv(SRC)
    shutil.copy(SRC, BACKUP)
    print(f"Backup saved to {BACKUP}")

    old_technique = c['primary_technique'].copy()
    new_technique = []
    new_flags = {t: [] for t in TECHNIQUE_PRECEDENCE}
    new_multi = []

    for payload in c['payload'].astype(str):
        eff = decode_payload(payload)
        flags, _ = technique_flags_fixed(eff)
        new_technique.append(primary_technique_fixed(flags))
        for t in TECHNIQUE_PRECEDENCE:
            new_flags[t].append(flags[t])
        new_multi.append(sum(flags.values()) > 1)

    c['primary_technique'] = new_technique
    for t in TECHNIQUE_PRECEDENCE:
        c[f'tech_{t}'] = new_flags[t]
    c['multi_technique'] = new_multi

    changed = (old_technique != c['primary_technique'])
    n_changed = int(changed.sum())

    print(f"\nRows where primary_technique changed: {n_changed} / {len(c)}")
    if n_changed > 0:
        print("\nChange breakdown (old -> new):")
        diff = pd.DataFrame({'old': old_technique[changed], 'new': c['primary_technique'][changed]})
        print(diff.value_counts().to_string())

    c.to_csv(SRC, index=False)
    print(f"\nSaved updated corpus to {SRC}")
    print("Only primary_technique / tech_* / multi_technique columns were touched.")
    print("label (malicious/benign), fingerprint, and obfuscation columns are unchanged.")
    print("\nNEXT STEP: run 'python src/train_technique.py' first to check how much")
    print("the headline technique-classification numbers actually move, before")
    print("re-running the rest of the technique-task experiments.")


if __name__ == '__main__':
    main()
