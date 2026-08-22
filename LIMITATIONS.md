# Known Limitations

## Exception classifier: vendor-name ambiguity (documented, not fixed)

**Finding:** The exception classifier achieves 72.7% cross-validated accuracy
overall, with perfect (100%) accuracy on structural exception types
(DUPLICATE_ENTRY, UNBOOKED_IN_LEDGER, and recovered CLEAN_MATCH near-misses)
but weaker performance (0-56%) on PARTIAL_PAYMENT, TIMING_DIFFERENCE, and
IN_TRANSIT_NO_BANK.

**Root cause:** With a limited vendor pool (15 vendors across 250
transactions), multiple genuine transactions from the same vendor appear in
the bank statement with near-identical narrations (e.g. "ZOMATO ONLINE
PAYMENT" appears for many distinct Zomato invoices). Vendor-name similarity
alone cannot disambiguate WHICH specific transaction belongs to which
invoice when several are plausible on amount/date grounds. Traced concretely
in build: for INV-00087 (a true PARTIAL_PAYMENT case), the correct bank
transaction (₹32,014, ~48% of invoice amount) scored a lower blended
confidence than an unrelated full-amount Zomato payment (₹68,501) for a
different invoice, because full-amount matches get a higher amount-closeness
component in the confidence formula.

**Why this is realistic, not a data bug:** This is a well-documented problem
in real-world reconciliation. It's precisely why production systems rely on
remittance references / UTR numbers rather than vendor name + amount alone.
Our synthetic bank narrations deliberately do not include such a reference,
so the model is being asked to solve a genuinely under-determined problem in
those cases -- the same way a human reconciler would need to open the actual
remittance advice to resolve it manually.

**What would fix it:** Adding a reference-number field to bank narrations
(simulating real remittance advice) and using exact/fuzzy reference match as
a high-weight disambiguating feature. Scoped out of this build to keep to
timeline; flagged here as the clear next iteration.

## Matcher: precision/recall trade-off on the fuzzy description threshold

Lowering `DESC_SIMILARITY_FUZZY_MIN` below 55 catches 2 additional true
partial-payment matches but reintroduces cross-vendor false positives (see
matcher.py comments and evaluate.py output). Current threshold favors
precision over recall. A production system would expose this as a tunable
with a precision/recall curve rather than a fixed constant.
