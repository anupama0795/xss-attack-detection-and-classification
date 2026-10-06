"""
briefing.py - MCP host for the Sentinel/XSS briefing.

Connects to your EXISTING MCP server (the Log Copilot / OpenAnt one on port 6789)
and calls the three XSS sibling tools you added there:
    analyze_xss_llama -> analyze_xss_phi3 -> analyze_xss_cohere
then merges their three opinions into one color-coded briefing on this side
(so your write_verdict / ai_verdict.csv is never touched).

If the server isn't running, it falls back to a stats summary so the dashboard
never breaks.
"""
import asyncio, json

MCP_URLS = ["http://127.0.0.1:6801/mcp/", "http://127.0.0.1:6801/mcp"]  # SplunkStrike MCP
RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

# severity -> colors (OpenAnt scheme; 'info' takes the indigo slot)
SEV_COLOR = {
    "critical": {"line": "#C0152F", "bg": "#FCE9EC", "tx": "#7A0D1E"},
    "high":     {"line": "#D9822B", "bg": "#FBEEDD", "tx": "#7A4410"},
    "medium":   {"line": "#E0A82E", "bg": "#FAF1D8", "tx": "#7A5B12"},
    "low":      {"line": "#3F9142", "bg": "#E7F3E5", "tx": "#1E4A1F"},
    "info":     {"line": "#5B53B0", "bg": "#ECEAF7", "tx": "#332C66"},
}
DEFAULT_OUTLOOK = {
    "critical": "Critical \u2014 active, high-volume XSS; block and escalate now.",
    "high":     "Elevated \u2014 confirmed XSS present; prioritise the flagged items.",
    "medium":   "Moderate \u2014 some risk; review uncertain items before clearing.",
    "low":      "Low \u2014 no malicious payloads detected in this batch.",
    "info":     "Informational \u2014 detections need manual confirmation.",
}

def _summary_text(s):
    techs = ", ".join(f"{k.replace('_',' ')} ({v})" for k, v in s.get("techniques", {}).items()) or "none confidently classified"
    return (f"{s.get('total',0)} payloads analyzed; {s.get('malicious',0)} flagged malicious "
            f"({s.get('xss_pct',0)}% of traffic), {s.get('benign',0)} benign, "
            f"{s.get('uncertain',0)} uncertain / possible novel. Techniques: {techs}.")

def _stats_floor(s):
    if s.get("malicious", 0) == 0:
        return "low"
    if s.get("xss_pct", 0) >= 70 or s.get("malicious", 0) >= 5:
        return "critical"
    return "high"

def _result_text(r):
    """Pull the tool's string return out of a FastMCP CallToolResult (version-tolerant)."""
    d = getattr(r, "data", None)
    if d is not None:
        return d if isinstance(d, str) else json.dumps(d)
    c = getattr(r, "content", None)
    if c:
        return getattr(c[0], "text", str(c[0]))
    return str(r)

def _merge(summary, takes):
    floor = _stats_floor(summary)
    risks = [t["risk"] if t["risk"] in RANK else floor for t in takes]
    combined = max([floor] + risks, key=lambda r: RANK.get(r, 0))
    agreement = "consensus" if len(set(risks)) <= 1 else "split"
    top = max(takes, key=lambda t: RANK.get(t["risk"], 0))
    techs = summary.get("techniques", {})
    tline = ", ".join(f"{k.replace('_',' ')} ({v})" for k, v in techs.items()) or "none confidently classified"
    headline = (f"Scanned {summary.get('total',0)} payload(s): {summary.get('malicious',0)} malicious, "
                f"{summary.get('benign',0)} benign. Techniques: {tline}.")
    if summary.get("uncertain", 0):
        headline += f" {summary['uncertain']} flagged uncertain / possible novel variant."
    return {"severity": combined, "agreement": agreement, "headline": headline,
            "risk_outlook": top.get("outlook") or DEFAULT_OUTLOOK[combined], "models": takes}

async def _mcp_briefing(summary):
    from fastmcp import Client
    text = _summary_text(summary)
    last = None
    for url in MCP_URLS:
        try:
            async with Client(url) as c:
                async def call(tool, name):
                    try:
                        r = await asyncio.wait_for(c.call_tool(tool, {"summary": text}), timeout=130)
                        raw = _result_text(r)
                        try:
                            v = json.loads(raw)
                        except Exception:
                            v = {"summary": raw[:240], "severity": "info", "risk_outlook": ""}
                        return {"model": name,
                                "risk": str(v.get("severity") or "info").lower(),
                                "assessment": v.get("summary", ""),
                                "outlook": v.get("risk_outlook", ""),
                                "available": True}
                    except Exception:
                        return {"model": name, "risk": "info", "assessment": "(unavailable)",
                                "outlook": "", "available": False}
                takes = list(await asyncio.gather(
                    call("analyze_xss_llama",  "llama"),
                    call("analyze_xss_phi3",   "phi3"),
                    call("analyze_xss_cohere", "cohere"),
                ))
                if not any(t.get("available") for t in takes):
                    raise RuntimeError("all MCP tools returned unavailable")
                return _merge(summary, takes)
        except Exception as e:
            last = e
    raise last or RuntimeError("MCP server not reachable on :6801")

def _fallback(summary, note=""):
    floor = _stats_floor(summary)
    techs = summary.get("techniques", {})
    tline = ", ".join(f"{k.replace('_',' ')} ({v})" for k, v in techs.items()) or "none confidently classified"
    head = (f"Scanned {summary.get('total',0)} payload(s): {summary.get('malicious',0)} malicious, "
            f"{summary.get('benign',0)} benign. Techniques: {tline}.")
    if summary.get("uncertain", 0):
        head += f" {summary['uncertain']} flagged uncertain / possible novel variant."
    return {"severity": floor, "agreement": "n/a", "headline": head,
            "risk_outlook": DEFAULT_OUTLOOK[floor], "models": [], "offline": True, "note": note}

def run_briefing(summary):
    try:
        b = asyncio.run(_mcp_briefing(summary))
    except Exception as e:
        b = _fallback(summary, note=f"{type(e).__name__}: {e}")
    b["color"] = SEV_COLOR.get(b.get("severity", "low"), SEV_COLOR["low"])
    for m in b.get("models", []):
        m["color"] = SEV_COLOR.get(m.get("risk", "info"), SEV_COLOR["info"])
    return b