import os
import json
import urllib.request
import urllib.error
import streamlit as st
from api import ClaimRequest, score_single_claim

API_URL = os.getenv("KESTREL_API_URL", "http://localhost:8000/predict")

st.set_page_config(page_title="Kestrel Home — Warranty Claim Review", layout="wide")
st.title("Kestrel Home — Pre-Payout Warranty Claim Risk Review")
st.caption("Local decision-support workbench for D2C Operations & Investigation Desk (40 reviews/month capacity)")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Submit Claim for Pre-Payout Check")
    with st.form("claim_form"):
        claim_id = st.text_input("Claim ID", value="WC713600")
        submitted_at = st.text_input("Submitted At (IST)", value="2026-07-15 14:30")
        partner_id = st.text_input("Partner ID", value="SP3118")
        sku = st.selectbox(
            "Product SKU",
            [
                "KH-AF-01", "KH-AF-02", "KH-AF-03",
                "KH-MG-01", "KH-MG-02", "KH-MG-03",
                "KH-WP-01", "KH-WP-02", "KH-WP-03",
                "KH-RV-01", "KH-RV-02", "KH-RV-03",
                "KH-IC-01", "KH-IC-02", "KH-IC-03",
                "KH-CF-01", "KH-CF-02", "KH-CF-03",
                "KH-RH-01", "KH-RH-02", "KH-RH-03",
            ],
            index=1,
        )
        product_serial = st.text_input("Product Serial", value="KH-884120931")
        days_since_purchase = st.number_input("Days Since Purchase", min_value=0, max_value=1500, value=45)
        claim_amount_inr = st.number_input("Claim Amount (INR)", min_value=1.0, max_value=100000.0, value=1995.0)
        photo_attached = st.radio("Photo Attached?", ["Y", "N"], index=1, horizontal=True)
        customer_prior_claims = st.number_input("Customer Prior Claims", min_value=0, max_value=20, value=1)
        claim_description = st.selectbox(
            "Fault Description",
            [
                "unit not heating", "motor not running", "display not working",
                "water leaking", "blade jammed", "burning smell",
                "loud noise while running", "power button not working",
                "remote not working", "filter indicator stuck",
                "not charging", "tripping mcb",
            ],
        )
        submitted = st.form_submit_button("Evaluate Claim Risk")

with col2:
    st.subheader("2. Investigation Desk Assessment")
    if submitted:
        try:
            payload = {
                "claim_id": claim_id,
                "submitted_at": submitted_at,
                "partner_id": partner_id.strip().upper(),
                "sku": sku,
                "product_serial": product_serial,
                "days_since_purchase": int(days_since_purchase),
                "claim_amount_inr": float(claim_amount_inr),
                "photo_attached": photo_attached,
                "claim_description": claim_description,
                "customer_prior_claims": int(customer_prior_claims),
            }
            try:
                req_http = urllib.request.Request(
                    API_URL,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_http, timeout=2) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    source_mode = f"FastAPI Endpoint ({API_URL})"
            except (urllib.error.URLError, TimeoutError):
                res = score_single_claim(ClaimRequest(**payload)).model_dump()
                source_mode = "Local Direct Scoring Engine (API server offline)"

            st.caption(f"Scored via: {source_mode}")
            st.metric("Fraud Risk Score", f"{res['fraud_risk_score']:.4f}", delta=res["risk_band"])
            if "HOLD" in res["recommended_action"]:
                st.error(f"**Action:** {res['recommended_action']}")
            else:
                st.success(f"**Action:** {res['recommended_action']}")

            st.markdown("**Key Risk Indicators:**")
            for r in res["reasons"]:
                st.markdown(f"- {r}")

            st.info(res["disclaimer"])
        except Exception as exc:
            st.error(f"Validation / Scoring Error: {exc}")
    else:
        st.write("Enter claim details on the left and click **Evaluate Claim Risk** to inspect risk score and reasons.")