# AI Finance Controller — Reconciliation + Exception Intelligence Agent

## What this does
Reconciles a 250-transaction batch across three synthetic finance sources
(invoices, ledger, bank statement), classifies every unresolved exception by
likely root cause using a Random Forest, and surfaces everything in an
interactive dashboard.

## Headline numbers (see outputs/summary.json for the full breakdown)
- Match rate: 86.8% (217 / 250 invoices reconciled)
- Matcher quality vs ground truth: 88.6% F1 (88.4% precision, 88.8% recall)
- Exception classifier: 72.7% cross-validated accuracy (100% on structural
  exception types, weaker on amount/timing-based ones — see LIMITATIONS.md)

## How to run

```bash
pip install -r requirements.txt

# Full pipeline (regenerates everything from scratch)
python3 src/generate_data.py       # synthetic invoices/ledger/bank data
python3 src/matcher.py             # two-pass reconciliation engine
python3 src/evaluate.py            # matcher accuracy vs ground truth
python3 -m src.build_features      # feature engineering for exceptions
python3 -m src.classify_exceptions # Random Forest exception classifier
python3 -m src.build_summary       # headline metrics -> outputs/summary.json

# Dashboard
streamlit run app.py
```

## Project structure
```
data/              synthetic invoices.csv, ledger.csv, bank_statement.csv, ground_truth.csv
outputs/           matched.csv, unmatched_exceptions.csv, exception_classified.csv, summary.json
src/
  generate_data.py    synthetic data generator with 7 injected discrepancy types
  matcher.py          two-pass reconciliation (exact -> fuzzy w/ confidence scoring)
  evaluate.py          matcher precision/recall/F1 against ground truth
  build_features.py    feature engineering for the exception classifier
  classify_exceptions.py  Random Forest w/ stratified 3-fold CV
  build_summary.py     aggregates all metrics into summary.json
app.py              Streamlit dashboard
LIMITATIONS.md      honest writeup of known weaknesses and why they exist
```

## Design choices worth knowing for Q&A
- **Ground truth is generated alongside the synthetic data**, so every
  accuracy number is measured, not eyeballed.
- **Matcher is two-pass**: exact fast-path, then fuzzy fallback with a
  confidence score (blend of description similarity, amount closeness, date
  closeness) — nothing gets silently auto-accepted at low confidence.
- **Acronym resolution**: pure fuzzy text matching can't resolve "TCS" vs
  "Tata Consultancy Services" — we added an explicit acronym-generation
  signal after finding this bug during evaluation.
- **Exception classifier uses stratified k-fold CV, not a single train/test
  split** — with only ~66 examples across 7 classes, a single split would be
  statistically noisy.
- **LIMITATIONS.md documents a real, traced root-cause finding**
  (vendor-name ambiguity when multiple same-vendor transactions exist)
  rather than hiding the classifier's weak spots.
