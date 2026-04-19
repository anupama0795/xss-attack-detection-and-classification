import re
import string

# ------------------------------------------------------------
# 67-FEATURE FULL EXTRACTOR FOR FINAL XSS MODEL (MATCHES CSV)
# ------------------------------------------------------------

def extract_full_features_from_payload(payload: str):
    if payload is None:
        payload = ""
    payload = str(payload)

    # SAFE DEFAULT RETURN LENGTH = 67
    try:
        # 1. URL features
        url_length = len(payload)
        url_special = len(re.findall(r"[^\w\s]", payload))
        url_tag_script = payload.lower().count("<script")
        url_tag_iframe = payload.lower().count("<iframe")
        url_attr_src = payload.lower().count("src=")
        url_event_onload = payload.lower().count("onload")
        url_event_onmouseover = payload.lower().count("onmouseover")
        url_cookie = payload.lower().count("cookie")
        url_number_keywords_param = len(re.findall(r"[a-zA-Z0-9_]+=", payload))
        url_number_domain = payload.count(".")

        # 2. HTML tag counts
        html_tags = [
            "script", "iframe", "meta", "object", "embed", "link", "svg",
            "frame", "form", "div", "style", "img", "input",
            "textarea"
        ]
        html_tag_counts = [payload.lower().count(f"<{tag}") for tag in html_tags]

        # 3. HTML attributes
        html_attrs = [
            "action", "background", "classid", "codebase", "href", "longdesc",
            "profile", "src", "usemap", "http-equiv"
        ]
        html_attr_counts = [payload.lower().count(attr) for attr in html_attrs]

        # 4. HTML events
        html_events = [
            "onblur", "onchange", "onclick", "onerror", "onfocus",
            "onkeydown", "onkeypress", "onkeyup", "onload", "onmousedown",
            "onmouseout", "onmouseover", "onmouseup", "onsubmit"
        ]
        html_event_counts = [payload.lower().count(evt) for evt in html_events]

        # 5. HTML keywords
        html_keyword_evil = payload.lower().count("evil")

        # 6. JS indicators
        js_file = int(".js" in payload.lower())
        js_pseudo_protocol = int("javascript:" in payload.lower())
        js_dom_location = payload.lower().count("location")
        js_dom_document = payload.lower().count("document")
        js_prop_cookie = payload.lower().count("cookie")
        js_prop_referrer = payload.lower().count("referrer")

        js_methods = [
            "write", "getelementsbytagname", "getelementbyid", "alert",
            "eval", "fromcharcode", "confirm"
        ]
        js_method_counts = [payload.lower().count(method) for method in js_methods]

        js_min_length = len(payload)
        js_min_define_function = payload.lower().count("function")
        js_min_function_calls = len(re.findall(r"\w+\(", payload))
        js_string_max_length = max([len(s) for s in re.findall(r"'([^']*)'|\"([^\"]*)\"", payload)] or [0])

        # 7. HTML length (fallback to payload length)
        html_length = len(payload)

        # COMBINE ALL FEATURES (SHOULD BE EXACTLY 67)
        features = [
            url_length, url_special, url_tag_script, url_tag_iframe, url_attr_src,
            url_event_onload, url_event_onmouseover, url_cookie, url_number_keywords_param,
            url_number_domain,
            *html_tag_counts,
            *html_attr_counts,
            *html_event_counts,
            html_keyword_evil,
            js_file, js_pseudo_protocol, js_dom_location, js_dom_document,
            js_prop_cookie, js_prop_referrer,
            *js_method_counts,
            js_min_length, js_min_define_function, js_min_function_calls,
            js_string_max_length,
            html_length
        ]

        return features

    except Exception:
        # If any error → return vector of 67 zeros
        return [0] * 67
