"""
Evaluation: score the matcher's output against ground_truth.csv.

This is what makes our accuracy number defensible in front of judges --
we're not just reporting "87% matched", we're reporting how many of those
matches were CORRECT, and where the matcher over- or under-triggers.
"""

import pandas as pd

DATA_DIR = "/home/claude/finance-controller/data"
OUT_DIR = "/home/claude/finance-controller/outputs"

gt = pd.read_csv(f"{DATA_DIR}/ground_truth.csv")
matched = pd.read_csv(f"{OUT_DIR}/matched.csv")
exceptions = pd.read_csv(f"{OUT_DIR}/unmatched_exceptions.csv")

# For every invoice, did the matcher correctly decide "should this match or not"?
should_match = set(gt[gt["true_reason"].isin(
    ["CLEAN_MATCH", "TIMING_DIFFERENCE", "FX_ROUNDING_DIFF", "PARTIAL_PAYMENT"]
)]["invoice_id"])
should_not_match = set(gt["invoice_id"]) - should_match  # duplicate/in-transit/unbooked cases

did_match = set(matched["invoice_id"])

true_positives = should_match & did_match
false_negatives = should_match - did_match          # should've matched, didn't
false_positives = should_not_match & did_match       # shouldn't have matched, but did

precision = len(true_positives) / len(did_match) if did_match else 0
recall = len(true_positives) / len(should_match) if should_match else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

print("=== MATCH DECISION QUALITY (should this invoice match at all?) ===")
print(f"Precision: {precision:.1%}  (of things we matched, how many should have matched)")
print(f"Recall:    {recall:.1%}  (of things that should match, how many we found)")
print(f"F1:        {f1:.1%}")
print(f"False positives (wrongly matched): {len(false_positives)} -> {sorted(false_positives)}")
print(f"False negatives (missed a match):  {len(false_negatives)} -> {sorted(false_negatives)}")
print()

# Cross-tab: for matched invoices, what was the true reason vs what match_type we assigned?
merged = matched.merge(gt, on="invoice_id", how="left")
print("=== For matched invoices: true_reason vs assigned match_type ===")
print(pd.crosstab(merged["true_reason"], merged["match_type"]))
print()

# amount_delta sanity check for FUZZY_PARTIAL -- are these really partial payments?
partials = merged[merged["match_type"] == "FUZZY_PARTIAL"]
print("=== FUZZY_PARTIAL matches: true reason breakdown ===")
print(partials["true_reason"].value_counts())
