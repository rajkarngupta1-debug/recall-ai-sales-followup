"""Recall AI — Classic ML Pipeline for Hot & Warm Sales Follow-Up Prioritization.

Zero heavy ML dependencies (pure NumPy + Pandas):
1. Masks PII (phones/emails) from synthetic Hinglish call transcripts.
2. Builds TF-IDF + Hinglish buying-signal + call-behavior features.
3. Trains an L2-regularized Logistic Regression classifier from scratch in NumPy.
4. Evaluates AUC-ROC and Top-20% Buyer Hit Rate on held-out calls.
5. Scores pending Hot & Warm follow-ups only, exports ranked CSVs, and builds a daily digest email.
"""
import os
import re
import html
from collections import Counter
import numpy as np
import pandas as pd

from pii_masker import mask_pii
from features import extract_domain_signals, summarize_signals, recommend_next_action

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class SimpleTfidf:
    """Lightweight unigram TF-IDF vectorizer in pure NumPy."""

    def __init__(self, max_features: int = 120):
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        docs = [tokenize(t) for t in texts]
        df_counts: Counter = Counter()
        for toks in docs:
            df_counts.update(set(toks))
        top_terms = [w for w, _ in df_counts.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(top_terms)}
        n_docs = len(docs)
        self.idf = np.array(
            [np.log((1 + n_docs) / (1 + df_counts[w])) + 1.0 for w in top_terms],
            dtype=np.float64,
        )
        return self.transform(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            if not toks:
                continue
            counts = Counter(toks)
            total = len(toks)
            for w, c in counts.items():
                if w in self.vocab:
                    j = self.vocab[w]
                    mat[i, j] = (c / total) * self.idf[j]
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat


class L2LogisticRegression:
    """Fast L2-regularized Logistic Regression trained via gradient descent."""

    def __init__(self, lr: float = 0.25, epochs: int = 600, l2: float = 0.05):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L2LogisticRegression":
        n, d = X.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.w + self.b)
            err = p - y
            grad_w = (X.T @ err) / n + self.l2 * self.w
            grad_b = float(np.mean(err))
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.w + self.b)


def roc_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic."""
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def top_k_hit_rate(y_true: np.ndarray, y_prob: np.ndarray, k: float = 0.20) -> tuple[float, float]:
    """Return (buyer_recall_in_top_k, precision_in_top_k)."""
    n_top = max(1, int(np.ceil(len(y_true) * k)))
    order = np.argsort(y_prob)[::-1][:n_top]
    total_buyers = max(1, int(np.sum(y_true)))
    recall = float(np.sum(y_true[order]) / total_buyers)
    precision = float(np.mean(y_true[order]))
    return recall, precision


def stratified_split(df: pd.DataFrame, target_col: str, test_size: float = 0.20, seed: int = 42):
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for cls in sorted(df[target_col].unique()):
        idx = df.index[df[target_col] == cls].to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        te_idx.extend(idx[:n_test])
        tr_idx.extend(idx[n_test:])
    return df.loc[tr_idx].reset_index(drop=True), df.loc[te_idx].reset_index(drop=True)


def render_digest_html(scored_df: pd.DataFrame, counselor: str) -> str:
    """Generate a single ranked daily follow-up digest email replacing per-lead alerts."""
    sub = scored_df[scored_df["counselor"] == counselor].sort_values("buy_probability", ascending=False)
    rows_html = []
    for rank, (_, r) in enumerate(sub.iterrows(), start=1):
        pct = f"{r['buy_probability'] * 100:.0f}%"
        badge_bg = "#C81E2B" if r["priority_tier"] == "HOT" else "#1E3A5F"
        rows_html.append(
            f"<tr>"
            f"<td style='padding:10px;border-bottom:1px solid #e5e7eb;font-weight:700;'>#{rank} · {html.escape(r['lead_id'])}</td>"
            f"<td style='padding:10px;border-bottom:1px solid #e5e7eb;'>{html.escape(r['course_track'])}</td>"
            f"<td style='padding:10px;border-bottom:1px solid #e5e7eb;'>"
            f"<span style='background:{badge_bg};color:#fff;padding:3px 8px;border-radius:12px;font-size:12px;font-weight:700;'>{pct} · {r['priority_tier']}</span></td>"
            f"<td style='padding:10px;border-bottom:1px solid #e5e7eb;color:#374151;'>{html.escape(r['detected_signals'])}</td>"
            f"<td style='padding:10px;border-bottom:1px solid #e5e7eb;font-weight:600;color:#111827;'>{html.escape(r['recommended_action'])}</td>"
            f"</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Recall AI Daily Follow-Up Digest</title></head>
<body style="font-family:Arial,sans-serif;background:#f5f6f8;margin:0;padding:24px;color:#1a1d24;">
  <div style="max-width:860px;margin:0 auto;background:#ffffff;border-radius:10px;overflow:hidden;border:1px solid #e5e7eb;">
    <div style="background:#16181D;color:#ffffff;padding:20px 24px;">
      <div style="font-size:11px;letter-spacing:1.2px;color:#f87171;font-weight:700;">RECALL AI · DAILY FOLLOW-UP DIGEST (HOT &amp; WARM ONLY)</div>
      <h1 style="margin:6px 0 4px;font-size:20px;">Prioritized Follow-Up Queue — {html.escape(counselor)}</h1>
      <p style="margin:0;font-size:13px;color:#d1d5db;">One ranked email replacing {len(sub)} individual CRM reminder alerts · Synthetic Demo Data</p>
    </div>
    <div style="padding:20px 24px;">
      <table style="width:100%;border-collapse:collapse;font-size:13px;">
        <thead>
          <tr style="background:#f3f4f6;text-align:left;color:#374151;">
            <th style="padding:10px;">Rank &amp; Lead</th>
            <th style="padding:10px;">Track</th>
            <th style="padding:10px;">Buy % · Tier</th>
            <th style="padding:10px;">Detected Buying Signals</th>
            <th style="padding:10px;">Recommended Next Action</th>
          </tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
      <p style="margin-top:16px;font-size:11px;color:#6b7280;">
        Note: PII (phone numbers &amp; emails) redacted before scoring. Model output supports counselor judgment — never replaces it.
      </p>
    </div>
  </div>
</body>
</html>"""


def main():
    # 1. Load & mask synthetic training data (Hot & Warm follow-ups only)
    train_df = pd.read_csv(os.path.join(DATA_DIR, "synthetic_training_calls.csv"))
    train_df = train_df[train_df["lead_status"].isin(["Hot", "Warm"])].copy()
    train_df["clean_transcript"] = train_df["transcript"].apply(mask_pii)

    # 2. Stratified 80/20 train/test split
    tr_df, te_df = stratified_split(train_df, "purchased", test_size=0.20, seed=42)
    y_train = tr_df["purchased"].to_numpy(dtype=np.float64)
    y_test = te_df["purchased"].to_numpy(dtype=np.float64)

    tfidf = SimpleTfidf(max_features=120)
    X_tr_txt = tfidf.fit_transform(tr_df["clean_transcript"].tolist())
    X_te_txt = tfidf.transform(te_df["clean_transcript"].tolist())

    dom_tr = extract_domain_signals(tr_df).to_numpy(dtype=np.float64)
    dom_te = extract_domain_signals(te_df).to_numpy(dtype=np.float64)
    mu = dom_tr.mean(axis=0)
    sd = np.where(dom_tr.std(axis=0) == 0, 1.0, dom_tr.std(axis=0))
    X_tr = np.hstack([X_tr_txt, (dom_tr - mu) / sd])
    X_te = np.hstack([X_te_txt, (dom_te - mu) / sd])

    model = L2LogisticRegression(lr=0.25, epochs=600, l2=0.05).fit(X_tr, y_train)
    y_prob = model.predict_proba(X_te)

    auc = roc_auc_score_np(y_test, y_prob)
    hit20, prec20 = top_k_hit_rate(y_test, y_prob, k=0.20)

    print("=== Offline Benchmark (Held-Out Synthetic Hot/Warm Calls) ===")
    print(f"Training rows: {len(tr_df)} | Held-out test rows: {len(te_df)}")
    print(f"AUC-ROC:               {auc:.3f}")
    print(f"Top-20% Buyer Recall:  {hit20 * 100:.1f}% of all buyers captured in top 20% calls")
    print(f"Top-20% Precision:     {prec20 * 100:.1f}% conversion rate inside top 20% leads")

    # 3. Score pending Hot & Warm queue
    queue_df = pd.read_csv(os.path.join(DATA_DIR, "pending_hot_warm_queue.csv"))
    queue_df = queue_df[queue_df["lead_status"].isin(["Hot", "Warm"])].copy().reset_index(drop=True)
    queue_df["clean_transcript"] = queue_df["transcript"].apply(mask_pii)

    q_txt = tfidf.transform(queue_df["clean_transcript"].tolist())
    q_dom_df = extract_domain_signals(queue_df)
    q_num = (q_dom_df.to_numpy(dtype=np.float64) - mu) / sd
    q_probs = model.predict_proba(np.hstack([q_txt, q_num]))

    queue_df["buy_probability"] = np.round(q_probs, 3)
    queue_df["priority_tier"] = np.where(queue_df["buy_probability"] >= 0.65, "HOT", "WARM")
    queue_df["detected_signals"] = [summarize_signals(q_dom_df.iloc[i]) for i in range(len(queue_df))]
    queue_df["recommended_action"] = [
        recommend_next_action(float(q_probs[i]), q_dom_df.iloc[i]) for i in range(len(queue_df))
    ]

    ranked_df = queue_df.sort_values(["counselor", "buy_probability"], ascending=[True, False])
    out_cols = [
        "counselor", "lead_id", "course_track", "lead_status", "buy_probability",
        "priority_tier", "sla_status", "hours_pending", "detected_signals", "recommended_action",
    ]
    ranked_csv = os.path.join(OUT_DIR, "ranked_followup_queue.csv")
    ranked_df[out_cols].to_csv(ranked_csv, index=False)

    # 4. Team Leader SLA summary CSV
    tl_rows = []
    for cname, grp in ranked_df.groupby("counselor"):
        tl_rows.append({
            "counselor": cname,
            "total_hot_warm": len(grp),
            "predicted_hot": int((grp["priority_tier"] == "HOT").sum()),
            "overdue_leads": int((grp["sla_status"] == "Overdue").sum()),
            "overdue_hot": int(((grp["priority_tier"] == "HOT") & (grp["sla_status"] == "Overdue")).sum()),
        })
    tl_summary = pd.DataFrame(tl_rows)
    tl_csv = os.path.join(OUT_DIR, "tl_sla_summary.csv")
    tl_summary.to_csv(tl_csv, index=False)

    # 5. Daily digest HTML for Counselor A
    digest_path = os.path.join(OUT_DIR, "sample_daily_digest.html")
    with open(digest_path, "w", encoding="utf-8") as f:
        f.write(render_digest_html(ranked_df, "Counselor A"))

    print("\n=== Generated Outputs ===")
    print(" - output/ranked_followup_queue.csv")
    print(" - output/tl_sla_summary.csv")
    print(" - output/sample_daily_digest.html")
    print("\n=== Team Leader SLA Summary ===")
    print(tl_summary.to_string(index=False))


if __name__ == "__main__":
    main()
