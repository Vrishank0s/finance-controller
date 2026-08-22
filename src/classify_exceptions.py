"""
Exception Reason Classifier
=============================
Trains a Random Forest to predict WHY an unmatched transaction failed to
reconcile, using the features built in build_features.py.

Evaluation uses stratified 3-fold cross-validation rather than a single
train/test split -- with only 66 examples across 7 classes, a single split
would be noisy and easy to get lucky (or unlucky) on. Cross-validation gives
a more honest accuracy estimate, and we report the full confusion matrix so
we can see exactly which reason codes get confused with each other, not just
a single headline number.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.impute import SimpleImputer

OUT_DIR = "/home/claude/finance-controller/outputs"

FEATURE_COLS = [
    "has_ledger", "missing_ledger", "is_duplicate", "has_stray_bank",
    "best_candidate_amount_ratio", "best_candidate_date_diff", "best_candidate_desc_score",
    "any_near_full_amount", "any_partial_amount", "any_high_desc_match", "n_plausible_candidates",
]


def load_features():
    df = pd.read_csv(f"{OUT_DIR}/exception_features.csv")
    X = df[FEATURE_COLS].copy()
    y = df["true_reason"].copy()
    return df, X, y


def train_and_evaluate():
    df, X, y = load_features()

    # missing candidate stats (e.g. no bank txn existed within any window)
    # are genuine signal, not noise -- impute with a sentinel far outside
    # the normal range so the tree can split on "no candidate found at all"
    imputer = SimpleImputer(strategy="constant", fill_value=-1)
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=2,
        class_weight="balanced", random_state=42,
    )

    # class counts are small (min class = 6) -> use 3-fold, not 5, so every
    # fold has at least 1-2 examples per class
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(clf, X_imputed, y, cv=skf)

    acc = accuracy_score(y, y_pred_cv)
    print("=== Cross-validated exception classifier performance (3-fold) ===")
    print(f"Overall accuracy: {acc:.1%}\n")
    print("Per-class precision/recall/F1:")
    print(classification_report(y, y_pred_cv, zero_division=0))

    labels = sorted(y.unique())
    cm = confusion_matrix(y, y_pred_cv, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    print("Confusion matrix:")
    print(cm_df.to_string())
    print()

    # Fit final model on ALL data for deployment (used to label the actual
    # exception report) -- the CV score above is what we quote as the honest
    # accuracy figure, this refit is just for producing final predictions.
    clf.fit(X_imputed, y)
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("Feature importances (final model):")
    print(importances.to_string())

    df["predicted_reason"] = clf.predict(X_imputed)
    df["predicted_confidence"] = clf.predict_proba(X_imputed).max(axis=1).round(3)
    df["cv_predicted_reason"] = y_pred_cv  # out-of-fold prediction, honest for reporting
    df.to_csv(f"{OUT_DIR}/exception_classified.csv", index=False)

    return acc, cm_df, importances


if __name__ == "__main__":
    train_and_evaluate()
