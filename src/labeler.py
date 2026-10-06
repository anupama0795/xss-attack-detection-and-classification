"""
labeler.py (v3) — Deterministic XSS technique labeling + obfuscation profiling.

Technique detected on a NORMALIZED, DECODED form (encoding/comments/junk can't
hide intent). Obfuscation measured on the RAW form. markup_injection requires a
DANGEROUS element/attribute. Noise/benign entries are flagged for removal.
No AI, no judgement calls — reproducible from these rules.
"""
import re, math, html, unicodedata
from urllib.parse import unquote
from collections import Counter

# ------------------------------ decoder -------------------------------------
RE_HEX_ESC_SEQ = re.compile(r'\\x([0-9a-fA-F]{2})')
RE_UNI_ESC_SEQ = re.compile(r'\\u([0-9a-fA-F]{4})')
RE_PCT_U       = re.compile(r'%u([0-9a-fA-F]{4})', re.I)
UTF7_MAP = {'+ADw-':'<','+AD4-':'>','+AC8-':'/','+AD0-':'=','+ADs-':';',
            '+ACI-':'"','+AGA-':'`','+ACU-':'%','+ACG-':'!'}

def decode_payload(p, max_passes=6):
    s = p
    for _ in range(max_passes):
        prev = s
        for k, v in UTF7_MAP.items():
            s = s.replace(k, v)
        try: s = unquote(s)                                  # %3C and (repeated) %253C
        except Exception: pass
        s = RE_PCT_U.sub(lambda m: chr(int(m.group(1), 16)), s)   # %u003c
        s = html.unescape(s)                                 # &#x3c; &#0000060; &lt;
        s = RE_HEX_ESC_SEQ.sub(lambda m: chr(int(m.group(1), 16)), s)
        s = RE_UNI_ESC_SEQ.sub(lambda m: chr(int(m.group(1), 16)), s)
        s = unicodedata.normalize('NFKC', s)                 # fold fullwidth ＜ -> <
        if s == prev: break
    return s

def _norm_for_technique(eff):
    """Strip comments & nested-tag tricks so technique detection sees true intent."""
    s = re.sub(r'/\*.*?\*/', '', eff, flags=re.S)            # /* */ insertion
    s = re.sub(r'<!--.*?-->', '', s, flags=re.S)             # html comments
    s = re.sub(r'<\s*([a-z]+)\s*<\s*script', '<script', s, flags=re.I)  # <scr<script>
    return s

# ----------------------------- technique rules -----------------------------
RE_SCRIPT     = re.compile(r'<\s*script', re.I)
RE_EVENT      = re.compile(r'\bon[a-z][a-z0-9_]*\s*=', re.I)
RE_EVENT_JUNK = re.compile(r'\bon[a-z]{3,}[^=<>a-z0-9]{1,40}=', re.I)   # onload!#$..=
RE_URI_PROTO  = re.compile(r'(javascript|vbscript)\s*:|data\s*:\s*text/html', re.I)
RE_HTML_TAG   = re.compile(r'<\s*[a-z][a-z0-9]*', re.I)
RE_JS_EXEC    = re.compile(r'\b(alert|prompt|confirm|eval|atob|settimeout|setinterval)\s*\(|'
                           r'\bdocument\.|\bwindow\.|fromcharcode|\)\s*;?\s*//', re.I)

DANGEROUS_EL  = re.compile(r'<\s*(iframe|object|embed|svg|base|meta|link|applet|frame|'
                           r'frameset|xml|import|isindex|form|video|audio|source|math|'
                           r'details|template|marquee|style|image)\b', re.I)
DANGEROUS_ATTR= re.compile(r'\b(srcdoc|datasrc|datafld|dataformatas|classid|formaction|'
                           r'xlink:href|dynsrc|lowsrc|background|v-bind|:id|ng-|action)\b', re.I)

TECHNIQUE_PRECEDENCE = ['script_based','event_handler','uri_protocol',
                        'markup_injection','js_context_injection']

def technique_flags(eff):
    t = _norm_for_technique(eff)
    has_script = bool(RE_SCRIPT.search(t))
    has_event  = bool(RE_EVENT.search(t) or RE_EVENT_JUNK.search(t))
    has_uri    = bool(RE_URI_PROTO.search(t))
    has_tag    = bool(RE_HTML_TAG.search(t))
    dangerous  = bool(DANGEROUS_EL.search(t) or DANGEROUS_ATTR.search(t))
    has_js     = bool(RE_JS_EXEC.search(t))
    return {
        'script_based':         has_script,
        'event_handler':        has_event,
        'uri_protocol':         has_uri,
        'markup_injection':     has_tag and dangerous and not (has_script or has_event or has_uri),
        'js_context_injection': has_js and not has_tag and not (has_script or has_event or has_uri),
    }, has_tag

def primary_technique(flags):
    for t in TECHNIQUE_PRECEDENCE:
        if flags[t]: return t
    return 'other'

# --------------------------- noise / benign filter --------------------------
RE_PROSE   = re.compile(r'^[A-Za-z][A-Za-z \-]+:?\s*$')      # "Cross Site Scripting ...:"
RE_COMMENT = re.compile(r'^\s*(<!--.*?-->|-->.*|//.*)\s*$', re.S)

def is_noise(p, eff, flags, has_tag):
    s = p.strip()
    if RE_PROSE.match(s): return 'prose_header'
    if RE_COMMENT.match(s): return 'comment'
    if len(s) < 8 and not (flags['script_based'] or flags['event_handler']): return 'fragment'
    if s.lower() in ('<script','</script>','</style>','onmouseover='): return 'fragment'
    # benign markup: has a tag, but no technique fired and no dangerous el/attr
    if has_tag and not any(flags.values()): return 'benign_markup'
    return None

# --------------------------- obfuscation profile ---------------------------
RE_HTML_ENTITY = re.compile(r'&#x?[0-9a-f]+;?|&[a-z]{2,};', re.I)
RE_URL_ENC     = re.compile(r'%[0-9a-f]{2}', re.I)
RE_DOUBLE_ENC  = re.compile(r'%25[0-9a-f]{2}', re.I)
RE_UNICODE_ESC = re.compile(r'\\u[0-9a-f]{4}', re.I)
RE_HEX_ESC     = re.compile(r'\\x[0-9a-f]{2}', re.I)
RE_FROMCHAR    = re.compile(r'fromcharcode', re.I)
RE_BASE64      = re.compile(r'atob\(|base64', re.I)
RE_EVALEXEC    = re.compile(r'\beval\(|settimeout\(|setinterval\(|function\(', re.I)
RE_PCTU_OBF    = re.compile(r'%u[0-9a-f]{4}', re.I)
RE_UTF7_OBF    = re.compile(r'\+A[A-Za-z0-9]{2}-')
RE_COMMENT_INS = re.compile(r'<[^>]*?/\*.*?\*/[^>]*?>|[a-z]/\*.*?\*/[a-z]', re.I|re.S)
RE_NESTED_TAG  = re.compile(r'<\s*[a-z]*\s*<\s*[a-z]', re.I)
RE_CTRL_WS     = re.compile(r'[\x00-\x1f]')

ENCODING_TECHNIQUES = {
    'html_entity': RE_HTML_ENTITY, 'url_encoding': RE_URL_ENC,
    'unicode_escape': RE_UNICODE_ESC, 'hex_escape': RE_HEX_ESC,
    'fromcharcode': RE_FROMCHAR, 'base64': RE_BASE64, 'eval_exec': RE_EVALEXEC,
    'percent_u': RE_PCTU_OBF, 'utf7': RE_UTF7_OBF,
    'comment_insertion': RE_COMMENT_INS, 'nested_tag': RE_NESTED_TAG,
}

def shannon_entropy(s):
    if not s: return 0.0
    n = len(s); c = Counter(s)
    return -sum((k/n)*math.log2(k/n) for k in c.values())

def charset_mix(s):
    return len({unicodedata.category(ch)[0] for ch in s if ch})

def obfuscation_profile(p):
    layers = {name: bool(rx.search(p)) for name, rx in ENCODING_TECHNIQUES.items()}
    depth = sum(layers.values())
    extra_ws = bool(RE_CTRL_WS.search(p))
    return {
        **{f'enc_{k}': v for k, v in layers.items()},
        'obfuscation_depth': depth,
        'double_encoded': bool(RE_DOUBLE_ENC.search(p)),
        'ws_control_evasion': extra_ws,
        'entropy': round(shannon_entropy(p), 3),
        'charset_mix': charset_mix(p),
        'is_obfuscated': depth > 0 or extra_ws or bool(RE_DOUBLE_ENC.search(p)),
    }

def fingerprint(p):
    """Structural family key. Normalizes the surface variations that create
    near-duplicate twins so they collapse to one leakage-safe group:
      numbers, whitespace, quotes, JS sink names, event-handler names, img/image."""
    f = str(p).lower()
    f = re.sub(r'\d+', 'N', f)                                   # numeric twins: alert(1)/alert(742)
    f = re.sub(r'\b(alert|prompt|confirm|eval|print)\b', 'SINK', f)  # sink swaps: alert/prompt/confirm
    f = re.sub(r'\bon[a-z]{2,}(\s*=)', r'ONEVT\1', f)            # event swaps: onerror/onload/onfocus
    f = re.sub(r'<\s*image\b', '<img', f)                        # tag alias: image/img
    f = re.sub(r'\s+', '', f)                                    # whitespace
    return f.replace('"', '').replace("'", '').replace('`', '')

def label(p):
    eff = decode_payload(p)
    flags, has_tag = technique_flags(eff)
    noise = is_noise(p, eff, flags, has_tag)
    prof = obfuscation_profile(p)
    gap = 0.0 if not p else round(1 - (len(set(p) & set(eff))/max(len(set(p)),1)), 3)
    return {
        'payload': p, 'effective': eff,
        'primary_technique': primary_technique(flags),
        **{f'tech_{k}': v for k, v in flags.items()},
        'multi_technique': sum(flags.values()) > 1,
        **prof, 'decode_changed': p != eff, 'decode_gap': gap,
        'noise_flag': noise or '', 'fingerprint': fingerprint(p),
    }
    