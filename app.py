import streamlit as st
import joblib
import numpy as np
import pandas as pd
import re
import os
import gdown

st.set_page_config(
    page_title="Phishing Detection System",
    page_icon="🛡️",
    layout="centered"
)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODELS = {
    "rf_url_model.pkl":   "1I5FBE3G0lOX3fqbGQPM19VwU-1Qfi1Or",
    "rf_email_model.pkl": "1kmMee-Jaf4HNwymNAeAHul_ChTVtXoZA",
}

MIN_SIZE_BYTES = 1_000_000  # real models are 60MB+/270MB+, anything under 1MB means a bad download

@st.cache_resource(show_spinner="Loading models — please wait...")
def load_models():
    for filename, file_id in MODELS.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path) and os.path.getsize(path) < MIN_SIZE_BYTES:
            os.remove(path)  # clear out corrupted/partial leftover from a bad prior download
        if not os.path.exists(path):
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, path, quiet=False, fuzzy=True)
        if os.path.getsize(path) < MIN_SIZE_BYTES:
            raise RuntimeError(
                f"{filename} downloaded incorrectly (only {os.path.getsize(path)} bytes). "
                "Check the Google Drive sharing permissions / file ID."
            )
    rf_url   = joblib.load(os.path.join(MODEL_DIR, "rf_url_model.pkl"))
    rf_email = joblib.load(os.path.join(MODEL_DIR, "rf_email_model.pkl"))
    return rf_url, rf_email

rf_url, rf_email = load_models()

URL_COLS = [
    'url_length', 'has_https', 'num_dots', 'num_hyphens',
    'num_slashes', 'has_ip', 'url_length_cat', 'has_at_symbol',
    'suspicious_word_count', 'nigerian_url_keyword',
    'num_subdomains', 'has_port'
]

EMAIL_COLS = [
    'text_length', 'word_count', 'url_count',
    'urgency_word_count', 'nigerian_keyword_count',
    'exclamation_count', 'caps_ratio', 'has_bvn',
    'has_otp', 'has_suspension', 'digit_count', 'avg_word_length'
]

nigerian_keywords = [
    "gtbank","accessbank","zenith","opay","palmpay",
    "firstbank","uba","fidelity","sterling","fcmb",
    "moniepoint","kuda","flutterwave","paystack",
    "nigeria","naira","ngn","nibss","bvn","ussd"
]
suspicious_words = [
    "login","signin","verify","secure","account",
    "update","banking","confirm","gtbank","accessbank",
    "zenith","opay","palmpay","uba","firstbank",
    "naira","nigeria","ngn","bvn","transfer"
]
urgency_words = [
    "urgent","immediately","verify","suspended","account",
    "click","confirm","limited","expire","winner","prize",
    "congratulations","bank","otp","password","login",
    "secure","update","alert","blocked","restricted",
    "unusual","unauthorized","bvn","nin","token","pin",
    "transfer","credit","debit","naira","ngn","ussd"
]
nigerian_banks = [
    "gtbank","access bank","accessbank","zenith","opay",
    "palmpay","firstbank","first bank","uba","fidelity",
    "sterling","fcmb","moniepoint","kuda","flutterwave","paystack"
]

def extract_url_features(url):
    s = url.lower()
    row = [
        len(s),
        1 if s.startswith("https") else 0,
        s.count("."),
        s.count("-"),
        s.count("/"),
        1 if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", s) else 0,
        0 if len(s) < 54 else (1 if len(s) < 75 else 2),
        1 if "@" in s else 0,
        sum(1 for w in suspicious_words if w in s),
        1 if any(w in s for w in nigerian_keywords) else 0,
        len(s.split(".")) - 2 if len(s.split(".")) > 2 else 0,
        1 if re.search(r":\d+", s) else 0,
    ]
    return pd.DataFrame([row], columns=URL_COLS)

def extract_email_features(subject, body):
    text = (subject + " " + body).lower()
    raw  = subject + " " + body
    words = text.split()
    row = [
        len(text),
        len(words),
        len(re.findall(r"http\S+|www\S+", raw)),
        sum(1 for w in urgency_words if w in text),
        sum(1 for w in nigerian_banks if w in text),
        raw.count("!"),
        sum(1 for c in raw if c.isupper()) / (len(raw) + 1),
        1 if "bvn" in text else 0,
        1 if "otp" in text else 0,
        1 if any(w in text for w in ["suspend","block","restrict","deactivat"]) else 0,
        sum(1 for c in text if c.isdigit()),
        np.mean([len(w) for w in words]) if words else 0,
    ]
    return pd.DataFrame([row], columns=EMAIL_COLS)

st.markdown("""
    <h1 style="text-align:center; color:#1A3557;">
        🛡️ Phishing Detection System
    </h1>
    <p style="text-align:center; color:#6B7A8D; font-size:16px;">
        ML-Based Phishing Detection for Nigerian Financial Institutions<br>
        <small>Olatunbosun Oladipo M. | University of Ibadan | 2026</small>
    </p>
    <hr>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔗 URL Checker", "📧 Email Checker"])

with tab1:
    st.subheader("Check a URL")
    st.caption("Paste any URL below to check if it is phishing or legitimate.")
    url_input = st.text_input("Enter URL", placeholder="e.g. http://gtbank-verify-bvn.com/login")

    if st.button("Check URL", key="url_btn"):
        if not url_input.strip():
            st.warning("Please enter a URL.")
        else:
            with st.spinner("Analysing URL..."):
                features = extract_url_features(url_input.strip())
                pred = rf_url.predict(features)[0]
                prob = rf_url.predict_proba(features)[0][pred] * 100
                st.markdown("---")
                if pred == 1:
                    st.error("🚨 PHISHING DETECTED")
                    st.metric("Confidence", f"{prob:.1f}%")
                    st.markdown("**This URL shows signs of phishing.** Do not enter any personal information, bank details, BVN or OTP on this site.")
                else:
                    st.success("✅ LEGITIMATE")
                    st.metric("Confidence", f"{prob:.1f}%")
                    st.markdown("**This URL appears legitimate.** Always stay cautious online.")
                with st.expander("See extracted features"):
                    st.dataframe(features.T.rename(columns={0: "Value"}))

with tab2:
    st.subheader("Check an Email")
    st.caption("Enter the email subject and body text below.")
    subj_input = st.text_input("Email Subject", placeholder="e.g. GTBank Alert: Your Account Has Been Suspended")
    body_input = st.text_area("Email Body", placeholder="Paste the email body here...", height=180)

    if st.button("Check Email", key="email_btn"):
        if not subj_input.strip() and not body_input.strip():
            st.warning("Please enter the email subject or body.")
        else:
            with st.spinner("Analysing email..."):
                features = extract_email_features(subj_input.strip(), body_input.strip())
                pred = rf_email.predict(features)[0]
                prob = rf_email.predict_proba(features)[0][pred] * 100
                st.markdown("---")
                if pred == 1:
                    st.error("🚨 PHISHING DETECTED")
                    st.metric("Confidence", f"{prob:.1f}%")
                    st.markdown("**This email shows signs of phishing.** Do not click any links, share your OTP, BVN or banking credentials.")
                else:
                    st.success("✅ LEGITIMATE")
                    st.metric("Confidence", f"{prob:.1f}%")
                    st.markdown("**This email appears legitimate.** Always verify with your bank directly if unsure.")
                with st.expander("See extracted features"):
                    st.dataframe(features.T.rename(columns={0: "Value"}))

st.markdown("""
    <hr>
    <p style="text-align:center; color:#6B7A8D; font-size:13px;">
        Development of a Machine Learning-Based Phishing Detection System
        for Nigerian Financial Institutions<br>
        University of Ibadan | Department of Computer Science | 2026
    </p>
""", unsafe_allow_html=True)
