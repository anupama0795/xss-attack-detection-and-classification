"""
app_streamlit.py - XSS analysis dashboard (Streamlit) with AI Security Briefing.

Run from the project root:
    streamlit run app_streamlit.py

The model produces every verdict; the AI briefing only narrates them.
Briefing uses Groq if GROQ_API_KEY is set, else a built-in plain-text summary.
"""
import os, sys, json
from collections import Counter
import pandas as pd
import streamlit as st
sys.path.insert(0, 'src')
from predict import predict

# ----------------------------- briefing -----------------------------------
def build_stats(preds):
    mal = [p for p in preds if p['is_malicious']]
    techs = Counter(p['technique'] for p in mal if p.get('technique') and not p['abstain'])
    return {'total': len(preds), 'malicious': len(mal), 'benign': len(preds)-len(mal),
            'techniques': dict(techs.most_common()),
            'uncertain': len([p for p in mal if p['abstain']]),
            'obfuscated': len([p for p in mal if p['obfuscation']['is_obfuscated']]),
            'obf_pct': round(100*len([p for p in mal if p['obfuscation']['is_obfuscated']])/len(mal),1) if mal else 0.0}

def template_briefing(s):
    if s['total'] == 0: return "No payloads submitted."
    out = [f"Scanned {s['total']} payload(s): {s['malicious']} flagged malicious, {s['benign']} benign."]
    if s['techniques']:
        out.append("Techniques observed: " + ", ".join(f"{k.replace('_',' ')} ({v})" for k,v in s['techniques'].items()) + ".")
    if s['uncertain']:
        out.append(f"{s['uncertain']} attack(s) flagged UNCERTAIN \u2014 no confident match to a known "
                   f"technique, indicating a possible novel/unseen variant for manual review.")
    if s['malicious']:
        out.append(f"Obfuscation present in {s['obf_pct']}% of malicious payloads.")
    out.append("Risk outlook: " + ("elevated \u2014 confirmed attacks present; review the uncertain items first."
               if s['malicious'] else "low \u2014 no malicious payloads in this batch."))
    return " ".join(out)

def llm_briefing(s):
    key = os.environ.get('GROQ_API_KEY')
    if not key: return template_briefing(s), "built-in summary"
    try:
        import requests
        prompt = ("You are a SOC assistant. Write a concise 3-5 sentence security briefing for these "
                  "XSS scan results. Use ONLY these numbers; invent nothing. JSON: " + json.dumps(s))
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": "openai/gpt-oss-120b", "messages":[{"role":"user","content":prompt}],
                  "temperature": 0.3, "max_tokens": 300}, timeout=30)
        return r.json()["choices"][0]["message"]["content"].strip(), "Groq llama-3.3-70b"
    except Exception as e:
        return template_briefing(s), f"summary (LLM error: {e})"

# ------------------------------- UI ---------------------------------------
st.set_page_config(page_title="Sentinel/XSS", page_icon="\U0001F6E1", layout="wide")

SAMPLE = ['<img src=x onerror=alert(1)>', 'javascript:alert(document.cookie)',
          '<p>Hello, welcome to my page</p>', '<svg/onload=confirm`1`>',
          '"><script>alert(String.fromCharCode(88,83,83))</script>',
          '<a href="/wiki/Home">Home</a>', '%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E',
          '<iframe srcdoc="&lt;script&gt;alert(1)&lt;/script&gt;">']

st.title("Sentinel\u2009/\u2009XSS")
st.caption("technique classification \u00b7 obfuscation profiling \u00b7 uncertainty-aware detection")

def load_sample(): st.session_state.inp = "\n".join(SAMPLE)

st.text_area("Payloads \u2014 one per line", key="inp", height=170,
             placeholder="<img src=x onerror=alert(1)>\njavascript:alert(document.cookie)\n<p>Hello world</p>")
c1, c2, _ = st.columns([1, 1, 6])
analyze = c1.button("Analyze", type="primary", use_container_width=True)
c2.button("Load sample", on_click=load_sample, use_container_width=True)

if analyze:
    lines = [l.strip() for l in st.session_state.get('inp','').splitlines() if l.strip()][:500]
    if not lines:
        st.warning("Enter at least one payload.")
    else:
        preds = [predict(p) for p in lines]
        stats = build_stats(preds)
        brief, src = llm_briefing(stats)

        # --- briefing panel ---
        with st.container(border=True):
            st.subheader("\U0001F6E1\uFE0F  AI Security Briefing")
            m = st.columns(5)
            m[0].metric("Total", stats['total'])
            m[1].metric("Malicious", stats['malicious'])
            m[2].metric("Benign", stats['benign'])
            m[3].metric("Uncertain / novel", stats['uncertain'])
            m[4].metric("Obfuscated", f"{stats['obf_pct']}%")
            st.write(brief)
            st.caption(f"briefing source: {src}")

        # --- results table ---
        rows = []
        for p in preds:
            if not p['is_malicious']:
                sev, verdict, conf = "\U0001F7E2", "benign", 1 - p['malicious_prob']
            elif p['abstain']:
                sev, verdict, conf = "\U0001F7E1", "uncertain / novel", p['technique_confidence']
            else:
                sev, verdict, conf = "\U0001F534", p['technique'].replace('_',' '), p['technique_confidence']
            rows.append({"": sev, "Payload": p['payload'], "Verdict": verdict,
                         "Confidence": float(conf or 0), "Malicious prob": float(p['malicious_prob']),
                         "Obfuscation": (f"depth {p['obfuscation']['depth']}" if p['obfuscation']['is_obfuscated'] else "\u2014")
                                        + (" \u00b7 encoding-hidden" if p['obfuscation']['hidden_by_encoding'] else "")})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "": st.column_config.TextColumn(width="small"),
            "Payload": st.column_config.TextColumn(width="large"),
            "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "Malicious prob": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        })
        st.caption("\U0001F7E1 amber = the model is not confident this matches a known technique \u2014 a possible novel/unseen variant flagged for review, not a silent guess.")