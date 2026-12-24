"""Streamlit app: predict the chance an SBA 7(a) loan defaults.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import add_features

MODEL_DIR = Path(__file__).parent / "model"


@st.cache_resource
def load_model():
    pipe = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    return pipe, meta


st.set_page_config(page_title="SBA Loan Default Predictor", page_icon="🏦")
pipe, meta = load_model()

st.title("SBA Loan Default Predictor")
st.write(
    f"Estimates the chance an SBA 7(a) loan is charged off, using an XGBoost model "
    f"trained on {meta['n_loans']:,} completed loans approved in fiscal years 1991–1999."
)

OTHER_BANK = "Other / not listed"
naics_options = ["Unknown"] + list(meta["naics"])

with st.form("loan"):
    c1, c2 = st.columns(2)
    gross = c1.number_input("Gross loan amount ($)", min_value=1_000, value=150_000, step=5_000)
    guaranteed = c2.number_input("SBA-guaranteed amount ($)", min_value=0, value=112_500, step=5_000)
    jobs = c1.number_input("Jobs supported", min_value=0, value=5, step=1)
    zip_code = c2.text_input("Borrower ZIP code", value="76706", max_chars=5)
    borr_state = c1.selectbox("Borrower state", meta["states"], index=meta["states"].index("TX"))
    bank_state = c2.selectbox("Bank state", meta["states"], index=meta["states"].index("TX"))
    method = st.selectbox("Processing method", meta["processing_methods"])
    age = st.selectbox("Business age", meta["business_ages"])
    naics = st.selectbox(
        "Industry (NAICS code)", naics_options,
        format_func=lambda c: c if c == "Unknown" else f"{c} – {meta['naics'][c]}",
    )
    bank = st.selectbox("Lender", [OTHER_BANK] + meta["banks"])
    franchise = st.checkbox("Franchise business")
    submitted = st.form_submit_button("Predict")

if submitted:
    if guaranteed > gross:
        st.error("The SBA-guaranteed amount can't be larger than the gross loan amount.")
        st.stop()
    if not (zip_code.isdigit() and len(zip_code) == 5):
        st.error("Enter a 5-digit ZIP code.")
        st.stop()

    row = pd.DataFrame([{
        "GrossApproval": float(gross),
        "SBAGuaranteedApproval": float(guaranteed),
        "JobsSupported": float(jobs),
        "is_franchise": int(franchise),
        "BorrState": borr_state,
        "BankState": bank_state,
        "ProcessingMethod": method,
        "BusinessAge": age,
        "NaicsCode": float(naics) if naics != "Unknown" else float("nan"),
        # an unseen bank name falls back to the overall default rate
        "BankName": bank if bank != OTHER_BANK else "Unknown",
        "BorrZip": zip_code,
    }])
    prob = float(pipe.predict_proba(add_features(row))[:, 1][0])
    base = meta["base_rate"]

    st.metric("Predicted chance of default", f"{prob:.1%}",
              delta=f"{(prob - base) * 100:+.1f} pts vs. average loan ({base:.1%})",
              delta_color="inverse")
    st.progress(min(prob, 1.0))

st.divider()
st.caption(
    f"Model check: trained on 1991–1997 loans and tested on 1998–1999 loans, "
    f"AUC {meta['test_auc']}. The 10% of test loans it rated riskiest defaulted "
    f"{meta['test_top10_default_rate']:.1%} of the time, vs {meta['test_default_rate']:.1%} overall. "
    "This is an educational project based on historical data, not financial advice."
)
