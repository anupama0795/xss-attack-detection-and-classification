"""
features.py — Phase 2 feature engineering for XSS detection & technique classification.

CIRCULARITY GUARD (critical): labels are rule-derived, so features must NOT encode
the rule outputs. We extract features ONLY from the RAW payload string:
  (1) hand-crafted lexical/statistical features (per-sample, no fitting -> no leakage)
  (2) char n-gram TF-IDF (DISCOVERED patterns; MUST be fit inside each CV fold)
  (3) the orthogonal obfuscation profile (describes encoding, not technique)

NEVER used as features: primary_technique, tech_* flags, multi_technique,
is_obfuscated, 'effective' (decoded answer), fingerprint, payload text itself.
"""
import re, math
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# columns from corpus.csv that would leak the label — never feed these to a model
LEAKY_COLUMNS = {
    'primary_technique', 'tech_script_based', 'tech_event_handler', 'tech_uri_protocol',
    'tech_markup_injection', 'tech_js_context_injection', 'multi_technique',
    'is_obfuscated', 'effective', 'fingerprint', 'payload', 'plen', 'label',
}

SPECIAL_CHARS = list('<>=\"\'`(){}[]/\\;:&%#+ ')
RE_PCT_HEX = re.compile(r'%[0-9a-f]{2}', re.I)
RE_ENTITY  = re.compile(r'&#x?[0-9a-f]+;?|&[a-z]{2,};', re.I)
RE_HEXESC  = re.compile(r'\\x[0-9a-f]{2}', re.I)
RE_UNIESC  = re.compile(r'\\u[0-9a-f]{4}', re.I)
RE_PCTU    = re.compile(r'%u[0-9a-f]{4}', re.I)

def _entropy(s):
    if not s: return 0.0
    n=len(s); c=Counter(s)
    return -sum((k/n)*math.log2(k/n) for k in c.values())

def _max_run(s):
    if not s: return 0
    best=run=1
    for i in range(1,len(s)):
        run = run+1 if s[i]==s[i-1] else 1
        best=max(best,run)
    return best

def lexical_features(p):
    """Per-sample features from the RAW string. No fitting; cannot leak across folds."""
    p = str(p); L = max(len(p), 1)
    f = {'len_total': len(p),
         'n_distinct': len(set(p)),
         'entropy': round(_entropy(p), 4),
         'max_char_run': _max_run(p),
         'ratio_upper': sum(c.isupper() for c in p)/L,
         'ratio_digit': sum(c.isdigit() for c in p)/L,
         'ratio_alpha': sum(c.isalpha() for c in p)/L,
         'ratio_space': sum(c.isspace() for c in p)/L,
         'n_control': sum(1 for c in p if ord(c) < 32),
         'ratio_special': sum(1 for c in p if not c.isalnum() and not c.isspace())/L}
    for ch in SPECIAL_CHARS:
        key = 'cnt_' + {'<':'lt','>':'gt','=':'eq','"':'dq',"'":'sq','`':'bt',
                        '(':'po',')':'pc','{':'bo','}':'bc','[':'sbo',']':'sbc',
                        '/':'sl','\\':'bs',';':'semi',':':'colon','&':'amp',
                        '%':'pct','#':'hash','+':'plus',' ':'sp'}[ch]
        f[key] = p.count(ch)
    # encoding markers (obfuscation signal, orthogonal to technique)
    f['n_pct_hex'] = len(RE_PCT_HEX.findall(p))
    f['n_entity']  = len(RE_ENTITY.findall(p))
    f['n_hexesc']  = len(RE_HEXESC.findall(p))
    f['n_uniesc']  = len(RE_UNIESC.findall(p))
    f['n_pctu']    = len(RE_PCTU.findall(p))
    return f

# obfuscation-profile columns that are SAFE to reuse as features (encoding, not technique)
SAFE_PROFILE_COLS = [
    'enc_html_entity','enc_url_encoding','enc_unicode_escape','enc_hex_escape',
    'enc_fromcharcode','enc_base64','enc_eval_exec','enc_percent_u','enc_utf7',
    'enc_comment_insertion','enc_nested_tag','obfuscation_depth','double_encoded',
    'ws_control_evasion','decode_gap','charset_mix',
]

def make_ngram_vectorizer():
    """Char n-gram TF-IDF. MUST be fit on TRAIN ONLY within each CV fold."""
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4),
                           min_df=3, max_features=3000, lowercase=True)