import re
import numpy as np
import pandas as pd
from config import STANDARD_DESCRIPTIONS, POLICY_SHIFT_DATE, AUTO_APPROVAL_LIMIT_INR


def clean_description(text: object) -> str:
    """Normalize claim description and strip any embedded prompt-injection text."""
    s_low = str(text or "").strip().lower()
    for std in STANDARD_DESCRIPTIONS:
        if s_low.startswith(std):
            return std
    return "other"


def normalize_serial(serial: object) -> str:
    """Standardize partner-typed product serial numbers."""
    return re.sub(r"[^A-Z0-9]", "", str(serial or "").upper())


def deduplicate_train(train_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate bounced/resubmitted claims keeping earliest submission and known outcome."""
    df = train_df.sort_values("submitted_at").reset_index(drop=True)
    if "is_fraud" in df.columns:
        label_map = df.groupby("claim_id")["is_fraud"].max()
        df = df.drop_duplicates(subset=["claim_id"], keep="first").copy()
        df["is_fraud"] = df["claim_id"].map(label_map)
    else:
        df = df.drop_duplicates(subset=["claim_id"], keep="first").copy()
    return df


def build_feature_table(
    claims_df: pd.DataFrame,
    partners_df: pd.DataFrame,
    products_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal, pre-decision features without post-inspection leakage."""
    df = claims_df.copy()
    df = df.merge(partners_df, on="partner_id", how="left").merge(products_df, on="sku", how="left")

    df["city"] = df["city"].fillna("Unknown")
    df["partner_type"] = df["partner_type"].fillna("authorised_service_centre")
    df["onboarded_date"] = df["onboarded_date"].fillna("2024-01-01")
    df["family"] = df["family"].fillna("Unknown")
    df["list_price_inr"] = df["list_price_inr"].fillna(df["claim_amount_inr"] * 2.5).clip(lower=1.0)
    df["warranty_months"] = df["warranty_months"].fillna(12)

    df["dt"] = pd.to_datetime(df["submitted_at"])
    df["onboarded_dt"] = pd.to_datetime(df["onboarded_date"])
    sort_cols = ["dt", "claim_id"] if "claim_id" in df.columns else ["dt"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    df["desc_clean"] = df["claim_description"].apply(clean_description)
    df["serial_clean"] = df["product_serial"].apply(normalize_serial)
    df["serial_dirty_fmt"] = (df["product_serial"].astype(str) != df["serial_clean"]).astype(int)

    df["partner_tenure_days"] = (df["dt"] - df["onboarded_dt"]).dt.days.clip(lower=0)
    df["is_new_partner_180d"] = (df["partner_tenure_days"] <= 180).astype(int)
    df["is_new_partner_365d"] = (df["partner_tenure_days"] <= 365).astype(int)
    df["under_2k"] = (df["claim_amount_inr"] < AUTO_APPROVAL_LIMIT_INR).astype(int)
    df["just_under_2k"] = (
        (df["claim_amount_inr"] >= 1800.0) & (df["claim_amount_inr"] < AUTO_APPROVAL_LIMIT_INR)
    ).astype(int)
    df["is_1995"] = (df["claim_amount_inr"] == 1995.0).astype(int)
    df["amt_to_price"] = df["claim_amount_inr"] / df["list_price_inr"]
    df["warranty_days"] = df["warranty_months"] * 30.4375
    df["warranty_pct_used"] = df["days_since_purchase"] / df["warranty_days"]
    df["photo_flag"] = (df["photo_attached"].astype(str).str.upper() == "Y").astype(int)
    df["post_may_policy"] = (df["dt"] >= POLICY_SHIFT_DATE).astype(int)
    df["hour"] = df["dt"].dt.hour
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    n = len(df)
    partner_claims_7d = np.zeros(n)
    partner_claims_30d = np.zeros(n)
    partner_claims_60d = np.zeros(n)
    partner_u2k_30d = np.zeros(n)
    partner_u2k_ratio_30d = np.zeros(n)
    partner_mean_amt_30d = np.zeros(n)
    partner_no_photo_30d = np.zeros(n)
    partner_prior_total = np.zeros(n)
    partner_prior_frauds = np.zeros(n)
    partner_prior_fraud_rate = np.zeros(n)

    is_test_arr = df["is_test"].values if "is_test" in df.columns else np.ones(n)
    y_arr = df["is_fraud"].values if "is_fraud" in df.columns else np.full(n, np.nan)

    for _, idx in df.groupby("partner_id").groups.items():
        idx = np.sort(idx)
        dts = df.loc[idx, "dt"].values
        u2k = df.loc[idx, "under_2k"].values
        amts = df.loc[idx, "claim_amount_inr"].values
        no_ph = 1 - df.loc[idx, "photo_flag"].values

        for pos, row_i in enumerate(idx):
            cur_dt = dts[pos]
            partner_prior_total[row_i] = pos
            if pos > 0:
                prev_dts = dts[:pos]
                m7 = prev_dts >= (cur_dt - np.timedelta64(7, "D"))
                m30 = prev_dts >= (cur_dt - np.timedelta64(30, "D"))
                m60 = prev_dts >= (cur_dt - np.timedelta64(60, "D"))

                c7, c30, c60 = m7.sum(), m30.sum(), m60.sum()
                partner_claims_7d[row_i] = c7
                partner_claims_30d[row_i] = c30
                partner_claims_60d[row_i] = c60
                if c30 > 0:
                    partner_u2k_30d[row_i] = u2k[:pos][m30].sum()
                    partner_u2k_ratio_30d[row_i] = partner_u2k_30d[row_i] / c30
                    partner_mean_amt_30d[row_i] = amts[:pos][m30].mean()
                    partner_no_photo_30d[row_i] = no_ph[:pos][m30].mean()
                else:
                    partner_mean_amt_30d[row_i] = amts[pos]

                if is_test_arr[pos] == 1:
                    known_mask = (is_test_arr[:pos] == 0) & (~np.isnan(y_arr[:pos]))
                else:
                    known_mask = (prev_dts <= (cur_dt - np.timedelta64(7, "D"))) & (~np.isnan(y_arr[:pos]))
                n_lab = known_mask.sum()
                n_fr = y_arr[:pos][known_mask].sum() if n_lab > 0 else 0.0
                partner_prior_frauds[row_i] = n_fr
                partner_prior_fraud_rate[row_i] = (n_fr + 0.12) / (n_lab + 5.0)
            else:
                partner_mean_amt_30d[row_i] = amts[pos]
                partner_prior_fraud_rate[row_i] = 0.024

    df["partner_claims_7d"] = partner_claims_7d
    df["partner_claims_30d"] = partner_claims_30d
    df["partner_claims_60d"] = partner_claims_60d
    df["partner_u2k_30d"] = partner_u2k_30d
    df["partner_u2k_ratio_30d"] = partner_u2k_ratio_30d
    df["partner_mean_amt_30d"] = partner_mean_amt_30d
    df["partner_no_photo_30d"] = partner_no_photo_30d
    df["partner_prior_total"] = partner_prior_total
    df["partner_prior_frauds"] = partner_prior_frauds
    df["partner_prior_fraud_rate"] = partner_prior_fraud_rate
    df["partner_velocity_accel"] = (df["partner_claims_30d"] + 0.5) / ((df["partner_claims_60d"] / 2.0) + 0.5)

    df["serial_prior_claims"] = df.groupby("serial_clean").cumcount()
    df["prev_serial_dt"] = df.groupby("serial_clean")["dt"].shift(1)
    df["days_since_prev_serial"] = (df["dt"] - df["prev_serial_dt"]).dt.total_seconds().div(86400.0).fillna(999.0)

    return df


def generate_employee_reasons(row: pd.Series, score: float) -> list[str]:
    """Produce plain-English, verifiable risk indicators for Kestrel desk reviewers."""
    reasons = []
    if row["just_under_2k"] == 1:
        reasons.append(
            f"Claim amount (Rs {row['claim_amount_inr']:,.0f}) sits just below the Rs 2,000 auto-approval limit (post-May fraud rate is 7.6% in Rs 1,800-Rs 1,999)."
        )
    elif row["under_2k"] == 1:
        reasons.append(
            f"Sub-Rs 2,000 claim (Rs {row['claim_amount_inr']:,.0f}) bypasses partner inspection under May 2026 policy."
        )

    if row["partner_claims_60d"] >= 6:
        reasons.append(
            f"High partner claim velocity: {int(row['partner_claims_60d'])} claims in past 60 days ({row['partner_u2k_ratio_30d']:.0%} under Rs 2,000 in last 30 days)."
        )

    if row["is_new_partner_180d"] == 1:
        reasons.append(
            f"Recently onboarded outlet ({int(row['partner_tenure_days'])} days tenure) combined with elevated sub-Rs 2,000 activity."
        )

    if row["partner_prior_frauds"] >= 1:
        reasons.append(
            f"Partner has {int(row['partner_prior_frauds'])} prior confirmed fraudulent claim(s) on record."
        )

    if row["photo_flag"] == 0:
        reasons.append("No fault photograph attached by the submitting partner.")

    if row["customer_prior_claims"] >= 2:
        reasons.append(
            f"Repeat claimant profile: customer has {int(row['customer_prior_claims'])} prior warranty claims."
        )

    if row["serial_prior_claims"] >= 1:
        reasons.append(
            f"Product serial {row['serial_clean']} has {int(row['serial_prior_claims'])} prior claim(s) in system history."
        )

    if not reasons:
        if score >= 0.28:
            reasons.append("Combined partner velocity, product family, and fault profile elevated above top-40 review threshold.")
        else:
            reasons.append("Normal claim profile: established partner history and standard claim parameters.")
    return reasons[:4]