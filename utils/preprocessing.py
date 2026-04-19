import re

def normalize_payload(payload: str) -> str:
    """
    Clean and normalize the user input before feature extraction.
    """
    if not isinstance(payload, str):
        payload = str(payload)

    payload = payload.strip()
    payload = payload.replace("\n", " ").replace("\r", " ")

    # Collapse multiple spaces
    payload = re.sub(r"\s+", " ", payload)

    return payload
