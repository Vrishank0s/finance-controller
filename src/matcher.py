"""
Reconciliation Matching Engine
================================
Two-pass strategy:
  Pass 1 (exact):  Invoice -> Ledger via ref_invoice_id (reliable FK).
                    Ledger -> Bank via exact amount + tight date window +
                    high description similarity. Fast path for clean matches.
  Pass 2 (fuzzy):   Whatever's left after Pass 1 gets a relaxed match attempt:
                    amount tolerance (%), wider date window, fuzzy description
                    score. Every fuzzy match carries a confidence score instead
                    of being silently accepted.

Anything still unmatched after both passes becomes an "exception" and is
handed off to the Random Forest classifier (stage 3) to predict WHY it
didn't match.
"""

import pandas as pd
from rapidfuzz import fuzz
from datetime import datetime

DATA_DIR = "/home/claude/finance-controller/data"
OUT_DIR = "/home/claude/finance-controller/outputs"

# ---- Tunable matching parameters (documented for defensibility) ----
EXACT_DATE_WINDOW_DAYS = 6        # clean payments settle within ~5 days
FUZZY_DATE_WINDOW_DAYS = 20       # catches timing-difference cases
AMOUNT_TOLERANCE_PCT = 0.03       # catches FX/rounding (up to 3% off)
DESC_SIMILARITY_EXACT_MIN = 70    # min fuzzy score to accept in exact pass
DESC_SIMILARITY_FUZZY_MIN = 55    # min fuzzy score to even consider in fuzzy pass
                                   # (raised from 40 -> caught a real bug where a
                                   # wrong-vendor bank txn was accepted as a "partial
                                   # payment" match purely on amount ratio; see eval)
PARTIAL_PAYMENT_MIN_RATIO = 0.3   # bank amount must be at least 30% of invoice
PARTIAL_PAYMENT_MAX_RATIO = 0.9   # and no more than 90%, else it's not "partial"


def load_data():
    invoices = pd.read_csv(f"{DATA_DIR}/invoices.csv", parse_dates=["invoice_date"])
    ledger = pd.read_csv(f"{DATA_DIR}/ledger.csv", parse_dates=["posted_date"])
    bank = pd.read_csv(f"{DATA_DIR}/bank_statement.csv", parse_dates=["value_date"])
    return invoices, ledger, bank


STOPWORDS = {"ltd", "pvt", "limited", "private", "inc", "co"}


def vendor_acronym(vendor: str) -> str:
    """Build an acronym from a vendor name, e.g. 'Tata Consultancy Services' -> 'TCS'.
    Real bank narrations frequently abbreviate vendors this way, and no amount
    of fuzzy string matching (token_set_ratio etc.) can recover this signal --
    it requires generating the acronym explicitly and checking for it."""
    words = [w for w in str(vendor).lower().replace("&", " ").split() if w not in STOPWORDS]
    return "".join(w[0] for w in words if w).lower()


def desc_score(a: str, b: str) -> float:
    """Combined description similarity: fuzzy token match + acronym match.
    NOTE: rapidfuzz does NOT lowercase by default -- without normalizing case
    here, "Reliance Retail Ltd" vs "RELIANCE RETAIL PAYMENT" scores as
    dissimilar even though they're obviously the same vendor. Always
    normalize case before scoring.

    NOTE 2: pure fuzzy token matching cannot resolve acronyms -- "Tata
    Consultancy Services" vs "TCS LTD PAYMENT" scores ~35 on token_set_ratio
    even though TCS is clearly the acronym of the vendor name. We add an
    explicit acronym check and take the max of the two signals."""
    a_clean, b_clean = str(a).lower(), str(b).lower()
    fuzzy = fuzz.token_set_ratio(a_clean, b_clean)

    acronym = vendor_acronym(a)
    # split on whitespace first (so "L&T" stays intact as one token), THEN
    # strip punctuation per-token for comparison -- stripping "&" globally
    # before splitting would break "L&T" into separate "l"/"t" tokens and
    # the acronym match would silently fail.
    b_tokens = ["".join(ch for ch in tok if ch.isalnum()) for tok in b_clean.split()]
    acronym_hit = 100.0 if (len(acronym) >= 2 and acronym in b_tokens) else 0.0

    return max(fuzzy, acronym_hit)


def match_invoice_to_ledger(invoices, ledger):
    """Reliable: ledger always references invoice_id directly."""
    merged = invoices.merge(ledger, left_on="invoice_id", right_on="ref_invoice_id",
                             how="left", suffixes=("_inv", "_gl"))
    return merged


def reconcile(invoices, ledger, bank):
    inv_ledger = match_invoice_to_ledger(invoices, ledger)

    bank_used = set()
    results = []

    # ---------------- PASS 1: EXACT MATCH ----------------
    for _, row in inv_ledger.iterrows():
        if pd.isna(row.get("gl_id")):
            continue  # no ledger entry at all -> handled as exception later

        candidates = bank[~bank["txn_id"].isin(bank_used)].copy()
        candidates["date_diff"] = (candidates["value_date"] - row["posted_date"]).dt.days.abs()
        candidates = candidates[candidates["date_diff"] <= EXACT_DATE_WINDOW_DAYS]
        candidates = candidates[candidates["amount"] == row["amount_gl"]]

        if candidates.empty:
            continue

        candidates["desc_score"] = candidates["narration"].apply(lambda n: desc_score(row["vendor"], n))
        candidates = candidates[candidates["desc_score"] >= DESC_SIMILARITY_EXACT_MIN]
        if candidates.empty:
            continue

        best = candidates.sort_values(["desc_score", "date_diff"], ascending=[False, True]).iloc[0]
        bank_used.add(best["txn_id"])
        results.append({
            "invoice_id": row["invoice_id"], "gl_id": row["gl_id"], "txn_id": best["txn_id"],
            "vendor": row["vendor"], "invoice_amount": row["amount_inv"], "bank_amount": best["amount"],
            "match_type": "EXACT", "confidence": 1.0,
            "amount_delta": round(row["amount_inv"] - best["amount"], 2),
        })

    matched_gl_ids = {r["gl_id"] for r in results}

    # ---------------- PASS 2: FUZZY MATCH ----------------
    for _, row in inv_ledger.iterrows():
        if pd.isna(row.get("gl_id")) or row["gl_id"] in matched_gl_ids:
            continue

        candidates = bank[~bank["txn_id"].isin(bank_used)].copy()
        candidates["date_diff"] = (candidates["value_date"] - row["posted_date"]).dt.days.abs()
        candidates = candidates[candidates["date_diff"] <= FUZZY_DATE_WINDOW_DAYS]

        candidates["amount_ratio"] = candidates["amount"] / row["amount_gl"]
        # accept either near-exact amount (FX/rounding) OR clear partial-payment range
        near_exact = candidates["amount_ratio"].between(1 - AMOUNT_TOLERANCE_PCT, 1 + AMOUNT_TOLERANCE_PCT)
        partial = candidates["amount_ratio"].between(PARTIAL_PAYMENT_MIN_RATIO, PARTIAL_PAYMENT_MAX_RATIO)
        candidates = candidates[near_exact | partial]
        if candidates.empty:
            continue

        candidates["desc_score"] = candidates["narration"].apply(lambda n: desc_score(row["vendor"], n))
        candidates = candidates[candidates["desc_score"] >= DESC_SIMILARITY_FUZZY_MIN]
        if candidates.empty:
            continue

        # confidence = weighted blend of description similarity, amount closeness, date closeness
        candidates["amt_closeness"] = 1 - (candidates["amount_ratio"] - 1).abs().clip(upper=1)
        candidates["date_closeness"] = 1 - (candidates["date_diff"] / FUZZY_DATE_WINDOW_DAYS).clip(upper=1)
        candidates["confidence"] = (
            0.5 * (candidates["desc_score"] / 100) +
            0.3 * candidates["amt_closeness"] +
            0.2 * candidates["date_closeness"]
        )

        best = candidates.sort_values("confidence", ascending=False).iloc[0]
        bank_used.add(best["txn_id"])

        subtype = "FUZZY_PARTIAL" if best["amount_ratio"] < (1 - AMOUNT_TOLERANCE_PCT) else "FUZZY_CLOSE_AMOUNT"
        results.append({
            "invoice_id": row["invoice_id"], "gl_id": row["gl_id"], "txn_id": best["txn_id"],
            "vendor": row["vendor"], "invoice_amount": row["amount_inv"], "bank_amount": best["amount"],
            "match_type": subtype, "confidence": round(float(best["confidence"]), 3),
            "amount_delta": round(row["amount_inv"] - best["amount"], 2),
        })

    matched_df = pd.DataFrame(results)
    matched_gl_final = set(matched_df["gl_id"]) if not matched_df.empty else set()
    matched_bank_final = set(matched_df["txn_id"]) if not matched_df.empty else set()

    # ---------------- WHAT'S LEFT = EXCEPTIONS ----------------
    exceptions = []

    # invoices with no ledger entry, or ledger entry that never matched a bank txn
    for _, row in inv_ledger.iterrows():
        if pd.isna(row.get("gl_id")):
            exceptions.append({
                "invoice_id": row["invoice_id"], "vendor": row["vendor"], "invoice_amount": row["amount_inv"],
                "invoice_date": row["invoice_date"], "gl_id": None, "posted_date": None,
                "txn_id": None, "bank_amount": None, "value_date": None,
                "exception_side": "MISSING_LEDGER_ENTRY",
            })
        elif row["gl_id"] not in matched_gl_final:
            exceptions.append({
                "invoice_id": row["invoice_id"], "vendor": row["vendor"], "invoice_amount": row["amount_inv"],
                "invoice_date": row["invoice_date"], "gl_id": row["gl_id"], "posted_date": row["posted_date"],
                "txn_id": None, "bank_amount": None, "value_date": None,
                "exception_side": "NO_BANK_MATCH",
            })

    # duplicate ledger rows for an invoice already matched -> flag explicitly
    dup_check = ledger.groupby("ref_invoice_id").size()
    duplicate_invoice_ids = dup_check[dup_check > 1].index.tolist()
    for inv_id in duplicate_invoice_ids:
        exceptions.append({
            "invoice_id": inv_id, "vendor": None, "invoice_amount": None,
            "invoice_date": None, "gl_id": "MULTIPLE", "posted_date": None,
            "txn_id": None, "bank_amount": None, "value_date": None,
            "exception_side": "DUPLICATE_LEDGER_ROWS",
        })

    # bank transactions that never got claimed by any invoice/ledger row
    unmatched_bank = bank[~bank["txn_id"].isin(matched_bank_final)]
    for _, row in unmatched_bank.iterrows():
        exceptions.append({
            "invoice_id": None, "vendor": None, "invoice_amount": None, "invoice_date": None,
            "gl_id": None, "posted_date": None,
            "txn_id": row["txn_id"], "bank_amount": row["amount"], "value_date": row["value_date"],
            "exception_side": "UNMATCHED_BANK_TXN",
        })

    exceptions_df = pd.DataFrame(exceptions)
    return matched_df, exceptions_df


if __name__ == "__main__":
    invoices, ledger, bank = load_data()
    matched_df, exceptions_df = reconcile(invoices, ledger, bank)

    matched_df.to_csv(f"{OUT_DIR}/matched.csv", index=False)
    exceptions_df.to_csv(f"{OUT_DIR}/unmatched_exceptions.csv", index=False)

    total_invoices = len(invoices)
    n_matched = len(matched_df)
    match_rate = n_matched / total_invoices * 100

    print(f"Total invoices:        {total_invoices}")
    print(f"Matched (exact+fuzzy): {n_matched}  ({match_rate:.1f}% match rate)")
    print(f"Exceptions logged:     {len(exceptions_df)}")
    print()
    print("Match type breakdown:")
    print(matched_df["match_type"].value_counts().to_string())
    print()
    print("Exception side breakdown:")
    print(exceptions_df["exception_side"].value_counts().to_string())
