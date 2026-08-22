"""
AI Finance Controller — Reconciliation Dashboard
===================================================
Run with: streamlit run app.py

Shows: match-rate KPIs, matcher accuracy (precision/recall/F1 against
ground truth), the exception classifier's cross-validated accuracy and
confusion matrix, and a drill-down table into every unresolved exception
with its predicted reason code and confidence.
"""

import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

DATA_DIR = "data"
OUT_DIR = "outputs"

st.set_page_config(page_title="AI Finance Controller", layout="wide", page_icon="📊")


@st.cache_data
def load_all():
    with open(f"{OUT_DIR}/summary.json") as f:
        summary = json.load(f)
    matched = pd.read_csv(f"{OUT_DIR}/matched.csv")
    classified = pd.read_csv(f"{OUT_DIR}/exception_classified.csv")
    invoices = pd.read_csv(f"{DATA_DIR}/invoices.csv")
    return summary, matched, classified, invoices


summary, matched, classified, invoices = load_all()

st.title("📊 AI Finance Controller")
st.caption("Reconciliation + exception intelligence agent — batch run over "
           f"{summary['total_invoices']} invoices, {summary['total_ledger_entries']} ledger entries, "
           f"{summary['total_bank_entries']} bank transactions.")

# ---------------- KPI ROW ----------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Match rate", f"{summary['match_rate_pct']}%", help="Invoices successfully reconciled to a bank payment")
k2.metric("Matcher F1", f"{summary['matcher_f1_pct']}%",
          help=f"Precision {summary['matcher_precision_pct']}% / Recall {summary['matcher_recall_pct']}%, measured against labeled ground truth")
k3.metric("Exceptions", summary['n_exceptions_canonical'], help="Unresolved after matching, handed to the classifier")
k4.metric("Classifier accuracy", f"{summary['classifier_accuracy_pct']}%",
          help="3-fold cross-validated accuracy predicting WHY each exception failed to match")
k5.metric("Total processed", summary['total_invoices'])

st.divider()

# ---------------- MATCH BREAKDOWN + EXCEPTION BREAKDOWN ----------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("How matches were found")
    mt = summary["match_type_breakdown"]
    fig = px.pie(names=list(mt.keys()), values=list(mt.values()), hole=0.5,
                 color_discrete_sequence=px.colors.sequential.Teal)
    fig.update_traces(textinfo="label+value")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("EXACT = fast-path exact amount+date+description match. "
               "FUZZY_CLOSE_AMOUNT = timing/FX tolerance. FUZZY_PARTIAL = partial payment pattern.")

with c2:
    st.subheader("Exceptions: predicted reason breakdown")
    pred = summary["exception_predicted_breakdown"]
    fig2 = px.bar(x=list(pred.values()), y=list(pred.keys()), orientation="h",
                   color=list(pred.keys()), color_discrete_sequence=px.colors.qualitative.Set2)
    fig2.update_layout(showlegend=False, xaxis_title="count", yaxis_title="")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("What the Random Forest classifier believes caused each unresolved exception.")

st.divider()

# ---------------- CLASSIFIER CONFUSION MATRIX ----------------
st.subheader("Classifier confusion matrix (cross-validated)")
st.caption("Rows = true reason, columns = predicted reason. Diagonal = correct. "
           "Structural exceptions (duplicates, unbooked entries) classify near-perfectly; "
           "amount/timing-based exceptions are genuinely harder — see Known Limitations below.")

labels = sorted(classified["true_reason"].unique())
cm = confusion_matrix(classified["true_reason"], classified["cv_predicted_reason"], labels=labels)
fig3 = go.Figure(data=go.Heatmap(
    z=cm, x=labels, y=labels, colorscale="Teal", text=cm, texttemplate="%{text}",
))
fig3.update_layout(xaxis_title="Predicted", yaxis_title="True", height=450)
st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ---------------- EXCEPTION DRILL-DOWN TABLE ----------------
st.subheader("Exception drill-down")
reason_filter = st.multiselect("Filter by predicted reason", options=sorted(classified["predicted_reason"].unique()))
view = classified.copy()
if reason_filter:
    view = view[view["predicted_reason"].isin(reason_filter)]

display_cols = ["invoice_id", "predicted_reason", "predicted_confidence", "true_reason",
                 "has_ledger", "missing_ledger", "is_duplicate", "has_stray_bank",
                 "best_candidate_amount_ratio", "best_candidate_date_diff", "best_candidate_desc_score"]
st.dataframe(view[display_cols].sort_values("predicted_confidence", ascending=False),
             use_container_width=True, height=350)

st.divider()

# ---------------- KNOWN LIMITATIONS ----------------
with st.expander("⚠️ Known limitations (read this before trusting the numbers blindly)"):
    st.markdown("""
**Classifier weak spot — vendor-name ambiguity.** With a limited vendor pool, several
genuine transactions from the same vendor can appear in the bank statement with near-identical
narrations. Vendor-name similarity alone can't tell them apart when several are plausible on
amount/date grounds — this is exactly why real systems use remittance references / UTR numbers.
Our synthetic data deliberately omits that field, so `PARTIAL_PAYMENT`, `TIMING_DIFFERENCE`, and
`IN_TRANSIT_NO_BANK` classification is genuinely harder (0–56% recall) than structural exceptions
like `DUPLICATE_ENTRY` and `UNBOOKED_IN_LEDGER` (100% recall).

**Matcher threshold trade-off.** The fuzzy description-similarity threshold (55) favors precision
over recall — it blocks 2 true partial-payment matches to avoid reintroducing a cross-vendor false
match we found and fixed during development. See `LIMITATIONS.md` for the full trace.
""")

st.caption("Built by Akshat Vaishnava — AI Finance Controller track")
