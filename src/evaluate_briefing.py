"""
evaluate_briefing.py — Comment #10: evaluate the AI briefing layer.

Feeds a set of synthetic-but-realistic batch summaries (built from the
technique-classification OOF results) through run_briefing(), so we get
REAL LLM output from the live MCP server (port 6801) + LM Studio (Phi-3).

This does NOT auto-score accuracy -- that needs a human (you) reading each
briefing against the ground-truth batch stats. This script's job is to
generate the batches + call the pipeline + save everything to a CSV you can
rate by hand.
"""
import sys, json, csv
import numpy as np

sys.path.insert(0, '.')  # so `from briefing import run_briefing` works if run from project root
from briefing import run_briefing

# ---- Build a handful of synthetic batches spanning different scenarios ----
# Each batch mimics what your XSS scanner would summarize after a run.
# techniques counts are illustrative; adjust to match realistic ratios from
# your actual technique-classification confusion matrix if you want more
# faithful batches.

BATCHES = [
    {"name": "clean_traffic",
     "total": 40, "malicious": 0, "benign": 40, "uncertain": 0,
     "xss_pct": 0.0, "techniques": {}},

    {"name": "single_event_handler",
     "total": 20, "malicious": 1, "benign": 19, "uncertain": 0,
     "xss_pct": 5.0, "techniques": {"event_handler": 1}},

    {"name": "moderate_mixed",
     "total": 30, "malicious": 6, "benign": 22, "uncertain": 2,
     "xss_pct": 20.0, "techniques": {"event_handler": 2, "script_based": 2, "uri_protocol": 2}},

    {"name": "heavy_script_based_attack",
     "total": 25, "malicious": 15, "benign": 8, "uncertain": 2,
     "xss_pct": 60.0, "techniques": {"script_based": 12, "event_handler": 3}},

    {"name": "obfuscation_heavy",
     "total": 18, "malicious": 10, "benign": 5, "uncertain": 3,
     "xss_pct": 55.6, "techniques": {"js_context_injection": 6, "uri_protocol": 4}},

    {"name": "high_uncertainty_novel",
     "total": 15, "malicious": 2, "benign": 6, "uncertain": 7,
     "xss_pct": 13.3, "techniques": {"markup_injection": 2}},

    {"name": "critical_flood",
     "total": 50, "malicious": 40, "benign": 5, "uncertain": 5,
     "xss_pct": 80.0, "techniques": {"script_based": 20, "event_handler": 15, "uri_protocol": 5}},
]

rows = []
for b in BATCHES:
    print(f"\n{'='*70}\nBatch: {b['name']}\n{'='*70}")
    print(f"  Ground truth stats: total={b['total']} malicious={b['malicious']} "
          f"benign={b['benign']} uncertain={b['uncertain']} xss_pct={b['xss_pct']}")
    print(f"  Ground truth techniques: {b['techniques']}")

    result = run_briefing(b)

    print(f"\n  --- BRIEFING OUTPUT ---")
    print(f"  Severity: {result.get('severity')}")
    print(f"  Agreement: {result.get('agreement')}")
    print(f"  Offline fallback used: {result.get('offline', False)}")
    print(f"  Headline: {result.get('headline')}")
    print(f"  Risk outlook: {result.get('risk_outlook')}")
    for m in result.get('models', []):
        print(f"    [{m['model']}] risk={m['risk']}  available={m.get('available')}")
        print(f"      assessment: {m.get('assessment','')[:200]}")

    rows.append({
        "batch_name": b['name'],
        "gt_total": b['total'], "gt_malicious": b['malicious'],
        "gt_benign": b['benign'], "gt_uncertain": b['uncertain'],
        "gt_xss_pct": b['xss_pct'], "gt_techniques": json.dumps(b['techniques']),
        "severity": result.get('severity'),
        "agreement": result.get('agreement'),
        "offline_fallback": result.get('offline', False),
        "headline": result.get('headline'),
        "risk_outlook": result.get('risk_outlook'),
        "models_json": json.dumps(result.get('models', [])),
        "human_accuracy_rating": "",   # <-- YOU fill this in: accurate / partial / inaccurate
        "human_notes": "",             # <-- YOU fill this in: why
    })

# ---- Save to CSV for manual rating ----
out_path = "briefing_evaluation.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\n\nSaved {len(rows)} batch results to {out_path}")
print("Open it, read each 'headline'/'risk_outlook' against the ground-truth")
print("columns, and fill in 'human_accuracy_rating' (accurate/partial/inaccurate)")
print("and 'human_notes' for each row. That rated CSV is your evidence for")
print("comment #10 in the paper.")