"""
Feature Engineering for Exception Classification
===================================================
Raw exception rows (NO_BANK_MATCH, MISSING_LEDGER_ENTRY, etc.) are too coarse
to tell us WHY something didn't match. This module computes richer features
for every exception -- crucially including "nearest candidate" signals (how
close was the best available bank transaction, even though it fell below the
matcher's acceptance threshold) so the classifier has real signal to learn
from, not just a structural flag.
"""

import pandas as pd
from src.matcher import load_data, match_invoice_to_ledger, desc_score, FUZZY_DATE_WINDOW_DAYS

DATA_DIR = "/home/claude/finance-controller/data"
OUT_DIR = "/home/claude/finance-controller/outputs"


def nearest_bank_candidate(ref_amount, ref_date, bank_df):
    """For a given (amount, date), find the single closest bank candidate
    within a generous window, regardless of whether it would pass the
    matcher's threshold. Returns its stats -- this is the signal that lets
    the classifier tell 'nothing exists' apart from 'something close exists
    but wasn't confident enough to auto-accept'."""
    if bank_df.empty or pd.isna(ref_date):
        return None

    cand = bank_df.copy()
    cand["date_diff"] = (cand["value_date"] - ref_date).dt.days.abs()
    cand = cand[cand["date_diff"] <= FUZZY_DATE_WINDOW_DAYS * 2]  # extra generous, just to look
    if cand.empty:
        return None

    cand["amount_ratio"] = cand["amount"] / ref_amount if ref_amount else None
    return cand.sort_values("date_diff").iloc[0]


def scan_candidates(ref_amount, ref_date, vendor, bank_df):
    """Scan ALL bank candidates within a generous window (not just the
    single nearest one) and derive richer signals. The original version only
    kept the closest-by-date candidate, which meant e.g. a partial-payment
    candidate 3 days out could be silently ignored in favor of an unrelated
    candidate 1 day out with a worse amount match. Scanning everything lets
    us ask separate yes/no questions -- "is there a near-full-amount
    candidate anywhere nearby?" vs "is there a partial-amount one?" -- which
    is what actually separates FX/TIMING/PARTIAL/IN_TRANSIT from each other."""
    empty = {
        "best_candidate_amount_ratio": None, "best_candidate_date_diff": None,
        "best_candidate_desc_score": None, "any_near_full_amount": 0,
        "any_partial_amount": 0, "any_high_desc_match": 0, "n_plausible_candidates": 0,
    }
    if bank_df.empty or pd.isna(ref_date) or ref_amount is None:
        return empty

    cand = bank_df.copy()
    cand["date_diff"] = (cand["value_date"] - ref_date).dt.days.abs()
    cand = cand[cand["date_diff"] <= FUZZY_DATE_WINDOW_DAYS * 2]
    if cand.empty:
        return empty

    cand["amount_ratio"] = cand["amount"] / ref_amount
    cand["desc_score"] = cand["narration"].apply(lambda n: desc_score(vendor, n))

    plausible = cand[cand["desc_score"] >= 50]
    any_near_full = int(((plausible["amount_ratio"].between(0.97, 1.03))).any()) if not plausible.empty else 0
    any_partial = int(((plausible["amount_ratio"].between(0.3, 0.9))).any()) if not plausible.empty else 0
    any_high_desc = int((cand["desc_score"] >= 70).any())

    # best overall candidate = matcher-style blended confidence, for the
    # single best-guess numeric features
    cand["amt_closeness"] = 1 - (cand["amount_ratio"] - 1).abs().clip(upper=1)
    cand["date_closeness"] = 1 - (cand["date_diff"] / (FUZZY_DATE_WINDOW_DAYS * 2)).clip(upper=1)
    cand["blend"] = 0.5 * (cand["desc_score"] / 100) + 0.3 * cand["amt_closeness"] + 0.2 * cand["date_closeness"]
    best = cand.sort_values("blend", ascending=False).iloc[0]

    return {
        "best_candidate_amount_ratio": round(float(best["amount_ratio"]), 3),
        "best_candidate_date_diff": int(best["date_diff"]),
        "best_candidate_desc_score": round(float(best["desc_score"]), 1),
        "any_near_full_amount": any_near_full,
        "any_partial_amount": any_partial,
        "any_high_desc_match": any_high_desc,
        "n_plausible_candidates": int(len(plausible)),
    }


def build_features():
    invoices, ledger, bank = load_data()
    exceptions = pd.read_csv(f"{OUT_DIR}/unmatched_exceptions.csv", parse_dates=[
        "invoice_date", "posted_date", "value_date"
    ])
    gt = pd.read_csv(f"{DATA_DIR}/ground_truth.csv")

    dup_check = ledger.groupby("ref_invoice_id").size()
    duplicate_invoice_ids = set(dup_check[dup_check > 1].index.tolist())

    # --- Consolidate to ONE row per canonical invoice_id ---
    # A single real-world exception can surface as MULTIPLE raw rows in
    # unmatched_exceptions.csv (e.g. a duplicate ledger entry shows up both
    # as a DUPLICATE_LEDGER_ROWS row AND a NO_BANK_MATCH row for the extra
    # gl_id; an unbooked payment shows up both as MISSING_LEDGER_ENTRY and
    # as an UNMATCHED_BANK_TXN for its stray bank record). Training on both
    # raw rows separately would teach the classifier contradictory feature
    # patterns for the same label, so we group by the invoice first.
    def recover_invoice_id(row):
        if pd.notna(row["invoice_id"]):
            return row["invoice_id"]
        if pd.notna(row["txn_id"]):
            idx = str(row["txn_id"]).split("-")[-1]
            return f"INV-{idx}"
        return None

    exceptions["canonical_invoice_id"] = exceptions.apply(recover_invoice_id, axis=1)

    rows = []
    for inv_id, group in exceptions.groupby("canonical_invoice_id"):
        sides = set(group["exception_side"])
        is_duplicate = "DUPLICATE_LEDGER_ROWS" in sides
        missing_ledger = "MISSING_LEDGER_ENTRY" in sides
        has_stray_bank = "UNMATCHED_BANK_TXN" in sides
        has_ledger = ("NO_BANK_MATCH" in sides) or is_duplicate

        inv_row = invoices[invoices["invoice_id"] == inv_id]
        ref_amount = float(inv_row["amount"].iloc[0]) if not inv_row.empty else None
        ref_date = inv_row["invoice_date"].iloc[0] if not inv_row.empty else None
        vendor = inv_row["vendor"].iloc[0] if not inv_row.empty else ""

        scan = scan_candidates(ref_amount, ref_date, vendor, bank)

        match = gt[gt["invoice_id"] == inv_id]
        true_reason = match["true_reason"].iloc[0] if not match.empty else "UNKNOWN"

        rows.append({
            "invoice_id": inv_id,
            "has_ledger": int(has_ledger),
            "missing_ledger": int(missing_ledger),
            "is_duplicate": int(is_duplicate),
            "has_stray_bank": int(has_stray_bank),
            **scan,
            "true_reason": true_reason,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    features = build_features()
    features.to_csv(f"{OUT_DIR}/exception_features.csv", index=False)
    print(f"Built features for {len(features)} exceptions")
    print()
    print("True reason distribution among exceptions:")
    print(features["true_reason"].value_counts().to_string())
    print()
    print(features.head(10).to_string())
