import joblib

# These must match the handcrafted features in feature_engineering.py
feature_list = [
    "script_tag",
    "iframe_tag",
    "img_tag",
    "on_event",
    "js_proto",
    "angle_brackets",
    "quotes",
    "semicolon",
    "equal_signs",
    "payload_length"
]

joblib.dump(feature_list, "models/feature_list.pkl")

print("feature_list.pkl generated successfully!")
