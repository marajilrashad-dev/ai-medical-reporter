"""
Explainability helpers for the Medical Report Explainer.

Idea: do NOT blindly trust the AI. For every finding we
  1) re-check the status with plain Python rules (value vs. reference range)
  2) check that the "evidence" line the AI quotes really exists in the report
  3) flag any disagreement so the user can see it
"""
import re

NUM = r"\d[\d,]*\.?\d*"


def norm(s: str) -> str:
    """Lowercase and keep only letters/digits so spacing differences do not matter."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _to_num(s: str) -> float:
    return float(s.replace(",", ""))


def first_number(text: str):
    m = re.search(NUM, text or "")
    return _to_num(m.group(0)) if m else None


def parse_range(rng: str):
    """Return (low, high). None means 'no limit on that side'. Returns None if unreadable."""
    r = (rng or "").replace("–", "-").replace("—", "-")
    m = re.search(rf"(<=|<|≤|less than|up to|upto)\s*({NUM})", r, re.I)
    if m:
        return (None, _to_num(m.group(2)))
    m = re.search(rf"(>=|>|≥|more than|greater than)\s*({NUM})", r, re.I)
    if m:
        return (_to_num(m.group(2)), None)
    m = re.search(rf"({NUM})\s*(?:-|to)\s*({NUM})", r, re.I)
    if m:
        lo, hi = _to_num(m.group(1)), _to_num(m.group(2))
        if lo <= hi:
            return (lo, hi)
    return None


def rule_status(value: str, rng: str):
    """'normal' / 'high' / 'low' by comparing the number with the range, or None if not possible."""
    v = first_number(value)
    pr = parse_range(rng)
    if v is None or pr is None:
        return None
    lo, hi = pr
    if lo is not None and v < lo:
        return "low"
    if hi is not None and v > hi:
        return "high"
    return "normal"


def enrich_findings(result: dict, report_text: str) -> dict:
    """Add verification fields to every finding."""
    nt = norm(report_text)
    for f in result.get("findings", []):
        ai_status = f.get("status", "unknown")
        rs = rule_status(f.get("value", ""), f.get("reference_range", ""))
        f["ai_status"] = ai_status
        f["rule_status"] = rs or "n/a"
        if rs:
            f["status"] = rs  # the rule check is more reliable than the AI for simple comparisons
            f["agree"] = (rs == ai_status) or (ai_status == "abnormal" and rs in ("high", "low"))
        else:
            f["agree"] = None
        ev = f.get("evidence", "")
        f["evidence_found"] = bool(norm(ev)) and norm(ev) in nt
    return result
