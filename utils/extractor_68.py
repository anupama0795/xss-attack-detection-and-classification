import joblib
import os
import re

# --- SAFE PATH FIX ---
# This ensures it finds the model folder regardless of where you run the script from
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR) # Goes up to XSS_FINAL

# Verified path based on your screenshots:
# Change "feature_list.pkl" to "feature_list_68.json" if that is your actual file
FEATURE_LIST_PATH = os.path.join(BASE_DIR, "utils", "feature_list_68.json")

# Safe loading: Checks if it's a JSON or a PKL
if FEATURE_LIST_PATH.endswith('.json'):
    import json
    with open(FEATURE_LIST_PATH, 'r') as f:
        feature_list = json.load(f)
else:
    feature_list = joblib.load(FEATURE_LIST_PATH)

def extract_full_features_from_payload(payload):
    payload = str(payload)
    
    # Logic remains UNCHANGED to protect backend integrity
    features = {f: 0 for f in feature_list}

    features["url_length"] = len(payload)
    features["url_special_characters"] = len(re.findall(r"[^A-Za-z0-9]", payload))
    features["html_length"] = payload.count("<") + payload.count(">")

    tags = re.findall(r"<\s*/?\s*([a-zA-Z0-9]+)", payload)
    for t in tags:
        key = f"html_tag_{t.lower()}"
        if key in features:
            features[key] += 1

    return features