"""
Synthetic Finance Reconciliation Dataset Generator
====================================================
Generates 3 linked sources (Invoices, Ledger, Bank Statement) from a common
set of ground-truth transactions, then deliberately injects realistic
discrepancies so the reconciliation engine has something real to solve.

Every injected discrepancy is logged with its TRUE reason code — this becomes
our ground truth for training/evaluating the exception classifier later, and
for reporting an honest, defensible match-rate/accuracy number.
"""

import random
import csv
from datetime import date, timedelta

random.seed(42)  # reproducibility -> you can defend your numbers to judges

VENDORS = [
    "Reliance Retail Ltd", "Tata Consultancy Services", "Adani Logistics",
    "Infosys BPM", "Bharti Airtel Ltd", "HDFC Ergo Insurance",
    "Larsen & Toubro", "Zomato Ltd", "Blue Dart Express",
    "Amazon Seller Services", "Flipkart Internet Pvt Ltd", "Ola Fleet Tech",
    "IndiGo Airlines", "Havells India", "Asian Paints Ltd",
]

BANK_ABBREV = {
    "Reliance Retail Ltd": "RELIANCE RETAIL",
    "Tata Consultancy Services": "TCS LTD",
    "Adani Logistics": "ADANI LOG PVT",
    "Infosys BPM": "INFOSYS BPM SERV",
    "Bharti Airtel Ltd": "AIRTEL PAYMENTS",
    "HDFC Ergo Insurance": "HDFC ERGO GIC",
    "Larsen & Toubro": "L&T CONSTR",
    "Zomato Ltd": "ZOMATO ONLINE",
    "Blue Dart Express": "BLUEDART EXP",
    "Amazon Seller Services": "AMZN SELLER SVC",
    "Flipkart Internet Pvt Ltd": "FLIPKART INTERNET",
    "Ola Fleet Tech": "OLA FLEET",
    "IndiGo Airlines": "INDIGO AIR",
    "Havells India": "HAVELLS IND",
    "Asian Paints Ltd": "ASIAN PAINTS",
}

ACCOUNT_CODES = ["AP-2001", "AP-2002", "OPEX-3010", "OPEX-3020", "CAPEX-4001"]

START_DATE = date(2026, 6, 1)
N_TRANSACTIONS = 250  # scaled up from the 50+ minimum: with ~8% weight per
                       # minority discrepancy type, a 65-record batch left
                       # only 1 example for 3 of 5 reason classes -- nowhere
                       # near enough to train or evaluate a classifier
                       # honestly. 250 records gives each class enough
                       # examples for a real stratified train/test split.


def random_date_offset(base: date, low: int, high: int) -> date:
    return base + timedelta(days=random.randint(low, high))


def make_base_transactions(n):
    txns = []
    for i in range(1, n + 1):
        vendor = random.choice(VENDORS)
        amount = round(random.uniform(5000, 250000), 2)
        invoice_date = random_date_offset(START_DATE, 0, 45)
        txns.append({
            "txn_key": f"TXN{i:04d}",
            "vendor": vendor,
            "amount": amount,
            "invoice_date": invoice_date,
        })
    return txns


def build_sources(base_txns):
    invoices, ledger, bank = [], [], []
    ground_truth = []  # txn_key -> true reason code (for evaluation)

    for idx, t in enumerate(base_txns, start=1):
        key = t["txn_key"]
        vendor = t["vendor"]
        amount = t["amount"]
        inv_date = t["invoice_date"]
        account = random.choice(ACCOUNT_CODES)

        # Always create the invoice record
        invoices.append({
            "invoice_id": f"INV-{idx:05d}",
            "txn_key": key,
            "vendor": vendor,
            "amount": amount,
            "invoice_date": inv_date.isoformat(),
            "description": f"Invoice for services - {vendor}",
        })

        # Decide which discrepancy (if any) to inject - weighted distribution
        roll = random.random()

        if roll < 0.45:
            # CLEAN MATCH (45%) - straightforward, ledger + bank both correct
            reason = "CLEAN_MATCH"
            ledger.append({
                "gl_id": f"GL-{idx:05d}",
                "ref_invoice_id": f"INV-{idx:05d}",
                "amount": amount,
                "posted_date": (inv_date + timedelta(days=random.randint(0, 2))).isoformat(),
                "description": f"Payment to {vendor}",
                "account_code": account,
            })
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": amount,
                "value_date": (inv_date + timedelta(days=random.randint(2, 5))).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PAYMENT",
            })

        elif roll < 0.58:
            # TIMING DIFFERENCE (13%) - bank settles much later than usual
            reason = "TIMING_DIFFERENCE"
            ledger.append({
                "gl_id": f"GL-{idx:05d}",
                "ref_invoice_id": f"INV-{idx:05d}",
                "amount": amount,
                "posted_date": (inv_date + timedelta(days=1)).isoformat(),
                "description": f"Payment to {vendor}",
                "account_code": account,
            })
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": amount,
                "value_date": (inv_date + timedelta(days=random.randint(9, 14))).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PAYMENT",
            })

        elif roll < 0.68:
            # FX / ROUNDING DIFFERENCE (10%) - small amount mismatch
            reason = "FX_ROUNDING_DIFF"
            adj = round(amount * random.uniform(0.001, 0.02), 2)
            ledger.append({
                "gl_id": f"GL-{idx:05d}",
                "ref_invoice_id": f"INV-{idx:05d}",
                "amount": amount,
                "posted_date": (inv_date + timedelta(days=1)).isoformat(),
                "description": f"Payment to {vendor}",
                "account_code": account,
            })
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": round(amount - adj, 2),
                "value_date": (inv_date + timedelta(days=3)).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PAYMENT FX ADJ",
            })

        elif roll < 0.76:
            # DUPLICATE LEDGER ENTRY (8%)
            reason = "DUPLICATE_ENTRY"
            for dup in range(2):
                ledger.append({
                    "gl_id": f"GL-{idx:05d}-{dup}",
                    "ref_invoice_id": f"INV-{idx:05d}",
                    "amount": amount,
                    "posted_date": (inv_date + timedelta(days=1)).isoformat(),
                    "description": f"Payment to {vendor}",
                    "account_code": account,
                })
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": amount,
                "value_date": (inv_date + timedelta(days=3)).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PAYMENT",
            })

        elif roll < 0.84:
            # MISSING BANK ENTRY - payment still in transit (8%)
            reason = "IN_TRANSIT_NO_BANK"
            ledger.append({
                "gl_id": f"GL-{idx:05d}",
                "ref_invoice_id": f"INV-{idx:05d}",
                "amount": amount,
                "posted_date": (inv_date + timedelta(days=1)).isoformat(),
                "description": f"Payment to {vendor}",
                "account_code": account,
            })
            # no bank record at all

        elif roll < 0.92:
            # MISSING LEDGER ENTRY - bank paid, accounting hasn't booked it (8%)
            reason = "UNBOOKED_IN_LEDGER"
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": amount,
                "value_date": (inv_date + timedelta(days=3)).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PAYMENT",
            })
            # no ledger record at all

        else:
            # PARTIAL PAYMENT (8%)
            reason = "PARTIAL_PAYMENT"
            partial_amount = round(amount * random.uniform(0.4, 0.75), 2)
            ledger.append({
                "gl_id": f"GL-{idx:05d}",
                "ref_invoice_id": f"INV-{idx:05d}",
                "amount": amount,
                "posted_date": (inv_date + timedelta(days=1)).isoformat(),
                "description": f"Payment to {vendor}",
                "account_code": account,
            })
            bank.append({
                "txn_id": f"BANK-{idx:05d}",
                "amount": partial_amount,
                "value_date": (inv_date + timedelta(days=3)).isoformat(),
                "narration": f"{BANK_ABBREV[vendor]} PART PAYMENT",
            })

        ground_truth.append({"txn_key": key, "invoice_id": f"INV-{idx:05d}", "true_reason": reason})

    return invoices, ledger, bank, ground_truth


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    base = make_base_transactions(N_TRANSACTIONS)
    invoices, ledger, bank, ground_truth = build_sources(base)

    write_csv("/home/claude/finance-controller/data/invoices.csv", invoices,
               ["invoice_id", "txn_key", "vendor", "amount", "invoice_date", "description"])
    write_csv("/home/claude/finance-controller/data/ledger.csv", ledger,
               ["gl_id", "ref_invoice_id", "amount", "posted_date", "description", "account_code"])
    write_csv("/home/claude/finance-controller/data/bank_statement.csv", bank,
               ["txn_id", "amount", "value_date", "narration"])
    write_csv("/home/claude/finance-controller/data/ground_truth.csv", ground_truth,
               ["txn_key", "invoice_id", "true_reason"])

    print(f"Generated {len(invoices)} invoices, {len(ledger)} ledger entries, {len(bank)} bank entries")
    from collections import Counter
    reason_counts = Counter(g["true_reason"] for g in ground_truth)
    print("\nReason code distribution (ground truth):")
    for reason, count in sorted(reason_counts.items()):
        print(f"  {reason:22s}: {count}")
