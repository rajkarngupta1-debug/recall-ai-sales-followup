"""Hinglish + English buying-signal feature extraction for sales call transcripts."""
import re
import pandas as pd

SIGNAL_PATTERNS = {
    "emi_fee_cue": r"\b(emi|installment|fee|fees|payment link|discount|scholarship)\b",
    "parent_involved": r"\b(papa|father|mummy|mother|parents)\b",
    "demo_requested": r"\b(demo|trial|sample class)\b",
    "ready_urgency_cue": r"\b(ready|today|tomorrow|confirm|enroll|book seat|evening|6 baje|aaj)\b",
    "hesitation_cue": r"\b(think about it|soch raha|confirm nahi|next week|explore|jaldi nahi|baad)\b",
}

SIGNAL_LABELS = {
    "emi_fee_cue": "Fee / EMI asked",
    "parent_involved": "Parent involved",
    "demo_requested": "Demo interest",
    "ready_urgency_cue": "Near-term urgency",
    "hesitation_cue": "Deferred / hesitant",
}


def extract_domain_signals(df: pd.DataFrame, text_col: str = "clean_transcript") -> pd.DataFrame:
    """Compute binary domain buying-signal flags from masked Hinglish transcripts."""
    feats = pd.DataFrame(index=df.index)
    lower_text = df[text_col].fillna("").str.lower()
    for name, pattern in SIGNAL_PATTERNS.items():
        feats[name] = lower_text.apply(lambda t: 1 if re.search(pattern, t) else 0)
    feats["call_duration_min"] = df["call_duration_sec"].astype(float) / 60.0
    feats["talk_ratio_student"] = df["talk_ratio_student"].astype(float)
    return feats


def summarize_signals(row: pd.Series) -> str:
    """Return human-readable buying quality points detected for a lead."""
    tags = [SIGNAL_LABELS[k] for k in SIGNAL_PATTERNS if row.get(k, 0) == 1]
    return " · ".join(tags) if tags else "General inquiry"


def recommend_next_action(prob: float, row: pd.Series) -> str:
    """Generate a concise, rule-grounded next action for the counselor digest."""
    if prob >= 0.65:
        if row.get("emi_fee_cue", 0) and row.get("demo_requested", 0):
            return "Call 1st: share EMI plan & demo slot today"
        if row.get("emi_fee_cue", 0):
            return "Call 1st: send EMI / scholarship payment link"
        return "Call 1st: confirm batch date & close enrollment"
    if prob >= 0.40:
        if row.get("demo_requested", 0):
            return "Send demo class link; follow up within 24h"
        if row.get("parent_involved", 0):
            return "Schedule callback when parent is available"
        return "Address fee/timing doubt & book follow-up"
    return "Keep in Warm nurture; confirm timeline before priority dial"
