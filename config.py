from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
MODEL_PATH = MODEL_DIR / "kestrel_fraud_bundle.joblib"
PREDICTIONS_PATH = ROOT_DIR / "predictions.csv"

POLICY_SHIFT_DATE = "2026-05-01"
MONTHLY_REVIEW_CAPACITY = 40
GOODWILL_COST_INR = 380.0
SERVICE_CONTACT_COST_INR = 260.0
AUTO_APPROVAL_LIMIT_INR = 2000.0

STANDARD_DESCRIPTIONS = {
    "remote not working",
    "loud noise while running",
    "power button not working",
    "motor not running",
    "filter indicator stuck",
    "water leaking",
    "not charging",
    "blade jammed",
    "burning smell",
    "tripping mcb",
    "unit not heating",
    "display not working",
}

NUM_COLS = [
    "days_since_purchase", "claim_amount_inr", "customer_prior_claims",
    "list_price_inr", "warranty_months", "partner_tenure_days",
    "is_new_partner_180d", "is_new_partner_365d", "under_2k", "just_under_2k",
    "is_1995", "amt_to_price", "warranty_pct_used", "photo_flag", "is_night",
    "partner_claims_7d", "partner_claims_30d", "partner_claims_60d",
    "partner_u2k_30d", "partner_u2k_ratio_30d", "partner_mean_amt_30d",
    "partner_no_photo_30d", "partner_prior_total", "partner_prior_frauds",
    "partner_prior_fraud_rate", "partner_velocity_accel",
    "serial_prior_claims", "days_since_prev_serial", "serial_dirty_fmt",
]

CAT_COLS = ["partner_type", "family", "desc_clean"]