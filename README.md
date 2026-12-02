# Recall AI — Sales Follow-Up Prioritization Engine

An open-source **Sales Operations & Classic ML prototype** that solves the "follow-up memory" gap in high-volume inside-sales teams.

Instead of flooding counselors with bare, per-lead CRM reminder emails (*"15 Minutes Remaining — Call Lead X"*), **Recall AI** connects pending **Hot & Warm** CRM follow-ups with call transcripts, masks PII, predicts conversion probability using Classic Machine Learning (TF-IDF + Hinglish/English buying signals + call behavior), and generates **one ranked daily follow-up digest email** plus a **Team Leader SLA summary**.

> **Privacy & Portfolio Notice:** All transcripts, lead IDs, and outcomes in this repository are **100% synthetic** and created solely for demonstration. No proprietary or real customer data is included.

---

## Why This Matters (Sales Operations Problem)
- **Context-free CRM alerts:** Per-lead reminder emails show only a lead name and time — zero conversation memory, objections, or urgency.
- **Unranked Hot & Warm queues:** Even when follow-ups are marked strictly on Hot and Warm leads, manual tags vary across counselors and high-intent buyers cool off waiting behind lower-urgency callbacks.
- **Siloed QA transcripts:** Call transcripts already exist in QA/audit tools but rarely inform daily follow-up prioritization or Team Leader mid-day coaching.

---

## Architecture (Scoped Strictly to Hot & Warm Follow-Ups)

```text
[1. CRM Hot/Warm Queue] + [2. Call Transcripts]
               │
               ▼  (PII Masking: redact phone numbers & emails)
[3. Hinglish Buying-Signal & TF-IDF Feature Extraction]
               │
               ▼  (Classic ML Classifier — L2 Logistic Regression / Hybrid Option)
[4. Conversion Probability Scoring & Priority Ranking]
               │
       ┌───────┴───────┐
       ▼               ▼
[5. Daily Digest]  [6. Team Leader SLA View]
(1 ranked email)   (Overdue Hot-lead alerts)
```

### Why Classic ML First?
- **Near-zero inference cost:** Scores thousands of pending Hot & Warm follow-ups in milliseconds without heavy per-call SaaS or LLM API bills.
- **Trained on real outcomes:** Learns directly from historical `purchased (1/0)` outcomes alongside Hinglish buying cues (EMI/fee questions, parent involvement, demo requests, near-term urgency).
- **Hybrid-ready:** Designed so LLM-extracted "quality points" can be plugged in as additional features and benchmarked on the same held-out test set using **AUC-ROC** and **Top-20% Buyer Hit Rate**.

---

## Repository Structure

```text
recall-ai-sales-followup/
├── data/
│   ├── synthetic_training_calls.csv   # 240 synthetic Hinglish/English Hot & Warm calls
│   └── pending_hot_warm_queue.csv     # 12 pending Hot & Warm leads across 3 counselors
├── src/
│   ├── pii_masker.py                  # Regex PII masking for phone numbers & emails
│   ├── features.py                    # Hinglish buying cues + next-action rules
│   └── train_and_score.py             # End-to-end training, evaluation & digest builder
├── output/
│   ├── ranked_followup_queue.csv      # Scored & ranked counselor queues
│   ├── tl_sla_summary.csv             # Team Leader overdue & Hot-lead rollup
│   └── sample_daily_digest.html       # Rendered daily follow-up email mockup
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python3 src/train_and_score.py
```

### Verified Run Output (Synthetic Dataset)
```text
=== Offline Benchmark (Held-Out Synthetic Hot/Warm Calls) ===
Training rows: 192 | Held-out test rows: 48
AUC-ROC:               0.757
Top-20% Buyer Recall:  31.8% of all buyers captured in top 20% calls
Top-20% Precision:     70.0% conversion rate inside top 20% leads

=== Generated Outputs ===
 - output/ranked_followup_queue.csv
 - output/tl_sla_summary.csv
 - output/sample_daily_digest.html

=== Team Leader SLA Summary ===
  counselor  total_hot_warm  predicted_hot  overdue_leads  overdue_hot
Counselor A               4              1              1            1
Counselor B               4              2              2            1
Counselor C               4              1              0            0
```

Open `output/sample_daily_digest.html` in any browser to preview the consolidated, priority-ranked daily counselor email.

---

## Author
**Raj Karn Gupta** — Sales Operations & Business Operations Team Lead · Building CRM, MIS, and AI workflow automations.
