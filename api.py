from typing import Literal, Optional
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from config import CAT_COLS, MODEL_PATH, NUM_COLS
from src.features import clean_description, generate_employee_reasons, normalize_serial

try:
    from fastapi import FastAPI, HTTPException
except ImportError:  # pragma: no cover
    FastAPI = None
    HTTPException = ValueError


class ClaimRequest(BaseModel):
    claim_id: str = Field(..., examples=["WC713600"])
    submitted_at: str = Field(..., examples=["2026-07-15 14:30"])
    partner_id: str = Field(..., examples=["SP3118"])
    sku: str = Field(..., examples=["KH-AF-02"])
    product_serial: str = Field(..., examples=["KH-884120931"])
    days_since_purchase: int = Field(..., ge=0, examples=[45])
    claim_amount_inr: float = Field(..., gt=0, examples=[1995.0])
    photo_attached: Literal["Y", "N"] = Field(..., examples=["N"])
    partner_inspected: Optional[Literal["Y", "N"]] = Field("N", examples=["N"])
    claim_description: str = Field(..., examples=["unit not heating"])
    customer_prior_claims: int = Field(0, ge=0, examples=[1])
    source: Optional[str] = Field("crm", examples=["crm"])


class ClaimResponse(BaseModel):
    claim_id: str
    fraud_risk_score: float
    risk_band: str
    recommended_action: str
    review_threshold: float
    reasons: list[str]
    disclaimer: str


_BUNDLE_CACHE = None


def load_bundle():
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model artifact not found at {MODEL_PATH}. Run `python train.py` first.")
        _BUNDLE_CACHE = joblib.load(MODEL_PATH)
    return _BUNDLE_CACHE


def score_single_claim(claim: ClaimRequest) -> ClaimResponse:
    try:
        dt = pd.to_datetime(claim.submitted_at)
        if pd.isna(dt):
            raise ValueError("Unparseable timestamp")
    except Exception as exc:
        raise ValueError(f"Invalid submitted_at timestamp: {exc}") from exc

    bundle = load_bundle()
    p_info = bundle["partner_lookup"].get(claim.partner_id, {})
    sku_info = bundle["product_lookup"].get(claim.sku, {})

    onboarded_dt = pd.to_datetime(p_info.get("onboarded_date", "2024-01-01"))
    tenure_days = max(0, int((dt - onboarded_dt).days))
    list_price = float(sku_info.get("list_price_inr", claim.claim_amount_inr * 2.5))
    warranty_months = int(sku_info.get("warranty_months", 12))
    serial_clean = normalize_serial(claim.product_serial)

    c30 = float(p_info.get("partner_claims_30d", 0.0))
    c60 = float(p_info.get("partner_claims_60d", 0.0))

    row = {
        "days_since_purchase": claim.days_since_purchase,
        "claim_amount_inr": claim.claim_amount_inr,
        "customer_prior_claims": claim.customer_prior_claims,
        "list_price_inr": list_price,
        "warranty_months": warranty_months,
        "partner_tenure_days": tenure_days,
        "is_new_partner_180d": int(tenure_days <= 180),
        "is_new_partner_365d": int(tenure_days <= 365),
        "under_2k": int(claim.claim_amount_inr < 2000.0),
        "just_under_2k": int(1800.0 <= claim.claim_amount_inr < 2000.0),
        "is_1995": int(claim.claim_amount_inr == 1995.0),
        "amt_to_price": claim.claim_amount_inr / max(1.0, list_price),
        "warranty_pct_used": claim.days_since_purchase / (warranty_months * 30.4375),
        "photo_flag": int(claim.photo_attached == "Y"),
        "is_night": int(dt.hour in [0, 1, 2, 3, 4, 5]),
        "partner_claims_7d": float(p_info.get("partner_claims_7d", 0.0)),
        "partner_claims_30d": c30,
        "partner_claims_60d": c60,
        "partner_u2k_30d": float(p_info.get("partner_u2k_30d", 0.0)),
        "partner_u2k_ratio_30d": float(p_info.get("partner_u2k_ratio_30d", 0.0)),
        "partner_mean_amt_30d": float(p_info.get("partner_mean_amt_30d", claim.claim_amount_inr)),
        "partner_no_photo_30d": float(p_info.get("partner_no_photo_30d", 0.0)),
        "partner_prior_total": float(p_info.get("partner_prior_total", 0.0)),
        "partner_prior_frauds": float(p_info.get("partner_prior_frauds", 0.0)),
        "partner_prior_fraud_rate": float(p_info.get("partner_prior_fraud_rate", 0.024)),
        "partner_velocity_accel": (c30 + 0.5) / ((c60 / 2.0) + 0.5),
        "serial_prior_claims": 0,
        "days_since_prev_serial": 999.0,
        "serial_dirty_fmt": int(claim.product_serial != serial_clean),
        "partner_type": p_info.get("partner_type", "authorised_service_centre"),
        "family": sku_info.get("family", "Air Fryer"),
        "desc_clean": clean_description(claim.claim_description),
        "serial_clean": serial_clean,
    }

    X = pd.DataFrame([row])[NUM_COLS + CAT_COLS]
    score = float(
        np.round(
            0.6 * bundle["lr_model"].predict_proba(X)[:, 1][0]
            + 0.4 * bundle["rf_model"].predict_proba(X)[:, 1][0],
            6,
        )
    )
    threshold = float(bundle["threshold_top40"])
    if score >= 0.65:
        band = "HIGH RISK"
        action = "HOLD FOR DESK REVIEW (Top-40 Priority Queue)"
    elif score >= threshold:
        band = "ELEVATED RISK"
        action = "HOLD FOR DESK REVIEW (Within Monthly 40-Claim Budget)"
    else:
        band = "LOW RISK"
        action = "PROCEED WITH STANDARD SETTLEMENT"

    reasons = generate_employee_reasons(pd.Series(row), score)
    return ClaimResponse(
        claim_id=claim.claim_id,
        fraud_risk_score=score,
        risk_band=band,
        recommended_action=action,
        review_threshold=round(threshold, 4),
        reasons=reasons,
        disclaimer="Risk indicator only — human desk verification required before adverse action or customer hold.",
    )


if FastAPI is not None:
    app = FastAPI(
        title="Kestrel Home — Warranty Fraud Review API",
        description="Pre-payout warranty fraud risk scoring & explainability service.",
        version="1.0.0",
    )

    @app.get("/health")
    def health_check():
        return {
            "status": "ok",
            "model_loaded": MODEL_PATH.exists(),
            "external_paid_api_required": False,
        }

    @app.post("/predict", response_model=ClaimResponse)
    def predict_endpoint(claim: ClaimRequest):
        try:
            return score_single_claim(claim)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
else:
    app = None