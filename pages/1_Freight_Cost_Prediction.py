import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Freight Cost Prediction",
    page_icon="🚚",
    layout="wide"
)

# -------------------- CSS --------------------
st.markdown("""
<style>

.title{
    font-size:35px;
    font-weight:bold;
    color:var(--text-color);
}

.subtitle{
    color:var(--text-color);
    opacity:.7;
}

.result-card{
    background:var(--secondary-background-color);
    border:1px solid rgba(128,128,128,.25);
    border-radius:12px;
    padding:20px;
    margin-top:20px;
}

.prediction{
    font-size:38px;
    font-weight:bold;
    color:#00C853;
}

</style>
""", unsafe_allow_html=True)

# -------------------- Load Model --------------------

BASE_DIR = Path(__file__).resolve().parent.parent

try:

    model = joblib.load(
    BASE_DIR / "Fright_Cost_Prediction" / "model" / "predict_freight_model.pkl"
    )
except:

    st.error("Unable to load model.")
    st.stop()

# -------------------- Header --------------------

st.markdown(
    '<p class="title">Freight Cost Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Predict expected freight charges using purchase information.</p>',
    unsafe_allow_html=True
)

st.divider()

# -------------------- Input --------------------

with st.form("freight_form"):

    dollars = st.number_input(
        "Purchase Amount ($)",
        min_value=0.0,
        value=1000.0
    )

    predict = st.form_submit_button(
        "Predict Freight Cost",
        use_container_width=True
    )
# -------------------- Prediction --------------------

if predict:

    X = pd.DataFrame({

        "Dollars": [dollars]

    })

    prediction = model.predict(X)[0]

    st.success("Prediction Completed")

    st.metric(
        label="Predicted Freight Cost",
        value=f"${prediction:,.2f}"
    )