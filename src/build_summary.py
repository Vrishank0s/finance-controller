"""
Build a single summary.json with all headline metrics, so the dashboard
just reads numbers instead of recomputing evaluation logic. Single source
of truth for every number we quote in the demo/report.
"""

import json
import pandas as pd
from sklearn.metrics import accuracy_score

DATA_DIR = "/home/claude/finance-controller/data"
OUT_DIR = "/home/claude/finance-controller/outputs"


def build_summary():
    invoices = pd.read_csv(f"{DATA_DIR}/invoices.csv")
    gt = pd.read_csv(f"{DATA_DIR}/ground_truth.csv")
    matched = pd.read_csv(f"{OUT_DIR}/matched.csv")
    exceptions = pd.read_csv(f"{OUT_DIR}/unmatched_exceptions.csv")
    classified = pd.read_csv(f"{OUT_DIR}/exception_classified.csv")

    total_invoices = len(invoices)
    n_matched = len(matched)
    match_rate = n_matched / total_invoices

    should_match = set(gt[gt["true_reason"].isin(
        ["CLEAN_MATCH", "TIMING_DIFFERENCE", "FX_ROUNDING_DIFF", "PARTIAL_PAYMENT"]
    )]["invoice_id"])
    did_match = set(matched["invoice_id"])
    tp = should_match & did_match
    precision = len(tp) / len(did_match) if did_match else 0
    recall = len(tp) / len(should_match) if should_match else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    clf_accuracy = accuracy_score(classified["true_reason"], classified["cv_predicted_reason"])

    summary = {
        "total_invoices": total_invoices,
        "total_ledger_entries": int(pd.read_csv(f"{DATA_DIR}/ledger.csv").shape[0]),
        "total_bank_entries": int(pd.read_csv(f"{DATA_DIR}/bank_statement.csv").shape[0]),
        "n_matched": n_matched,
        "match_rate_pct": round(match_rate * 100, 1),
        "matcher_precision_pct": round(precision * 100, 1),
        "matcher_recall_pct": round(recall * 100, 1),
        "matcher_f1_pct": round(f1 * 100, 1),
        "n_exceptions_raw": len(exceptions),
        "n_exceptions_canonical": len(classified),
        "classifier_accuracy_pct": round(clf_accuracy * 100, 1),
        "match_type_breakdown": matched["match_type"].value_counts().to_dict(),
        "exception_predicted_breakdown": classified["predicted_reason"].value_counts().to_dict(),
        "exception_true_breakdown": classified["true_reason"].value_counts().to_dict(),
    }

    with open(f"{OUT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_summary()
