import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CAT_COLS,
    DATA_DIR,
    DOCS_DIR,
    GOODWILL_COST_INR,
    SERVICE_CONTACT_COST_INR,
    MODEL_DIR,
    MODEL_PATH,
    MONTHLY_REVIEW_CAPACITY,
    NUM_COLS,
    POLICY_SHIFT_DATE,
    PREDICTIONS_PATH,
)
from src.features import build_feature_table, deduplicate_train


def _build_ensemble():
    prep_lr = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    prep_rf = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    lr = Pipeline([
        ("prep", prep_lr),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.2, random_state=42)),
    ])
    rf = Pipeline([
        ("prep", prep_rf),
        ("clf", RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=42)),
    ])
    return lr, rf


def run_training():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_raw = pd.read_csv(DATA_DIR / "test_unlabelled.csv")
    partners = pd.read_csv(DATA_DIR / "partners.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    train_dedup = deduplicate_train(train_raw)
    train_dedup["is_test"] = 0
    test_c = test_raw.copy()
    test_c["is_test"] = 1
    test_c["is_fraud"] = np.nan

    full = build_feature_table(pd.concat([train_dedup, test_c], ignore_index=True), partners, products)
    train_feat = full[full["is_test"] == 0].copy()
    test_feat = full[full["is_test"] == 1].copy()

    lab_df = train_feat[train_feat["is_fraud"].notna()].copy()
    lab_df["is_fraud"] = lab_df["is_fraud"].astype(int)

    # Out-of-time validation on June 2026
    tr_may = lab_df[(lab_df["dt"] >= POLICY_SHIFT_DATE) & (lab_df["dt"] < "2026-06-01")]
    va_jun = lab_df[lab_df["dt"] >= "2026-06-01"].copy()

    lr_val, rf_val = _build_ensemble()
    lr_val.fit(tr_may[NUM_COLS + CAT_COLS], tr_may["is_fraud"])
    rf_val.fit(tr_may[NUM_COLS + CAT_COLS], tr_may["is_fraud"])
    va_jun["score"] = (
        0.6 * lr_val.predict_proba(va_jun[NUM_COLS + CAT_COLS])[:, 1]
        + 0.4 * rf_val.predict_proba(va_jun[NUM_COLS + CAT_COLS])[:, 1]
    )

    va_sorted = va_jun.sort_values("score", ascending=False).reset_index(drop=True)
    top_k = va_sorted.head(MONTHLY_REVIEW_CAPACITY)
    tp = int(top_k["is_fraud"].sum())
    fp = MONTHLY_REVIEW_CAPACITY - tp
    fn = int(va_sorted["is_fraud"].sum()) - tp
    tn = int((va_sorted["is_fraud"] == 0).sum()) - fp
    estimated_avoided_payout = float(top_k.loc[top_k["is_fraud"] == 1, "claim_amount_inr"].sum())
    goodwill = float(fp * GOODWILL_COST_INR)
    contact_cost_fp_only = float(fp * SERVICE_CONTACT_COST_INR)
    contact_cost_all_40 = float(MONTHLY_REVIEW_CAPACITY * SERVICE_CONTACT_COST_INR)
    net_direct_hold = estimated_avoided_payout - goodwill
    net_with_fp_contact = estimated_avoided_payout - goodwill - contact_cost_fp_only
    net_with_all_40_contact = estimated_avoided_payout - goodwill - contact_cost_all_40
    cutoff_score = float(va_sorted.loc[MONTHLY_REVIEW_CAPACITY - 1, "score"])

    metrics = {
        "val_month": "2026-06",
        "val_records": int(len(va_sorted)),
        "val_frauds": int(va_sorted["is_fraud"].sum()),
        "val_non_frauds": int((va_sorted["is_fraud"] == 0).sum()),
        "pr_auc": round(float(average_precision_score(va_sorted["is_fraud"], va_sorted["score"])), 4),
        "roc_auc": round(float(roc_auc_score(va_sorted["is_fraud"], va_sorted["score"])), 4),
        "top40_tp": tp,
        "top40_fp": fp,
        "top40_fn": fn,
        "top40_tn": tn,
        "top40_precision": round(tp / MONTHLY_REVIEW_CAPACITY, 4),
        "top40_recall": round(tp / float(va_sorted["is_fraud"].sum()), 4),
        "top40_f1": round(2 * tp / (2 * tp + fp + fn), 4),
        "overall_accuracy_at_top40": round((tp + tn) / len(va_sorted), 4),
        "error_rate_at_top40": round((fp + fn) / len(va_sorted), 4),
        "threshold_top40": round(cutoff_score, 4),
        "estimated_avoided_payout_inr": round(estimated_avoided_payout, 2),
        "goodwill_cost_inr": round(goodwill, 2),
        "service_contact_cost_fp_only_inr": round(contact_cost_fp_only, 2),
        "service_contact_cost_all_40_inr": round(contact_cost_all_40, 2),
        "net_savings_direct_hold_only_inr": round(net_direct_hold, 2),
        "net_savings_with_fp_contact_inr": round(net_with_fp_contact, 2),
        "net_savings_with_all_40_contact_inr": round(net_with_all_40_contact, 2),
        "net_rupees_per_claim_direct_only": round(net_direct_hold / MONTHLY_REVIEW_CAPACITY, 2),
        "net_rupees_per_claim_with_all_40_contact": round(net_with_all_40_contact / MONTHLY_REVIEW_CAPACITY, 2),
    }

    (DOCS_DIR / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Final production fit on all post-May 2026 labelled claims
    tr_prod = lab_df[lab_df["dt"] >= POLICY_SHIFT_DATE]
    lr_prod, rf_prod = _build_ensemble()
    lr_prod.fit(tr_prod[NUM_COLS + CAT_COLS], tr_prod["is_fraud"])
    rf_prod.fit(tr_prod[NUM_COLS + CAT_COLS], tr_prod["is_fraud"])

    test_feat["score"] = np.round(
        0.6 * lr_prod.predict_proba(test_feat[NUM_COLS + CAT_COLS])[:, 1]
        + 0.4 * rf_prod.predict_proba(test_feat[NUM_COLS + CAT_COLS])[:, 1],
        6,
    )
    sub = sample_sub[["claim_id"]].merge(test_feat[["claim_id", "score"]], on="claim_id", how="left")
    sub.to_csv(PREDICTIONS_PATH, index=False)

    partner_stats = (
        full.groupby("partner_id")
        .agg(
            partner_claims_7d=("partner_claims_7d", "last"),
            partner_claims_30d=("partner_claims_30d", "last"),
            partner_claims_60d=("partner_claims_60d", "last"),
            partner_u2k_30d=("partner_u2k_30d", "last"),
            partner_u2k_ratio_30d=("partner_u2k_ratio_30d", "last"),
            partner_mean_amt_30d=("partner_mean_amt_30d", "last"),
            partner_no_photo_30d=("partner_no_photo_30d", "last"),
            partner_prior_total=("partner_prior_total", "last"),
            partner_prior_frauds=("partner_prior_frauds", "last"),
            partner_prior_fraud_rate=("partner_prior_fraud_rate", "last"),
        )
        .reset_index()
        .merge(partners, on="partner_id", how="right")
    )

    bundle = {
        "lr_model": lr_prod,
        "rf_model": rf_prod,
        "threshold_top40": cutoff_score,
        "metrics": metrics,
        "partner_lookup": partner_stats.set_index("partner_id").to_dict(orient="index"),
        "product_lookup": products.set_index("sku").to_dict(orient="index"),
    }
    joblib.dump(bundle, MODEL_PATH)
    print("Training complete. Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run_training()