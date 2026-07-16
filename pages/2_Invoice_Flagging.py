import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Invoice Flagging",
    page_icon="🚩",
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

.result{
    background:var(--secondary-background-color);
    border:1px solid rgba(128,128,128,.25);
    border-radius:12px;
    padding:20px;
    margin-top:20px;
}

.flag{
    color:#E53935;
    font-size:40px;
    font-weight:bold;
}

.normal{
    color:#2E7D32;
    font-size:40px;
    font-weight:bold;
}

.score{
    font-size:22px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -------------------- Load Model --------------------

BASE_DIR = Path(__file__).resolve().parent.parent

try:

    model = joblib.load(
    BASE_DIR / "invoice_flagging" / "models" / "xgboost.pkl")

    scaler = joblib.load(
    BASE_DIR / "invoice_flagging" / "models" / "classifier_scaler.pkl")

except:

    st.error("Model not found.")
    st.stop()

# -------------------- Header --------------------

st.markdown(
    '<p class="title">Invoice Flagging</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Detect suspicious invoices using Machine Learning.</p>',
    unsafe_allow_html=True
)

st.divider()

# -------------------- Form --------------------

with st.form("flag_form"):

    col1,col2 = st.columns(2)

    with col1:

        invoice_quantity = st.number_input(
            "Invoice Quantity",
            min_value=0,
            value=500000
        )

        invoice_dollars = st.number_input(
            "Invoice Dollars",
            min_value=0.0,
            value=4500000.0
        )

        freight = st.number_input(
            "Freight",
            min_value=0.0,
            value=2000.0
        )

        days_to_pay = st.number_input(
            "Days To Pay",
            min_value=0,
            value=39
        )

    with col2:

        total_brand = st.number_input(
            "Total Brand",
            min_value=1,
            value=50
        )

        total_item_quantity = st.number_input(
            "Total Item Quantity",
            min_value=1,
            value=50090
        )

        total_item_dollars = st.number_input(
            "Total Item Dollars",
            min_value=0.0,
            value=40099887.0
        )

    predict = st.form_submit_button(
        "Check Invoice",
        use_container_width=True
    )

# -------------------- Prediction --------------------

if predict:

    X = pd.DataFrame({

        "invoice_quantity":[invoice_quantity],

        "invoice_dollars":[invoice_dollars],

        "freight":[freight],

        "days_to_pay":[days_to_pay],

        "total_brand":[total_brand],

        "total_item_quantity":[total_item_quantity],

        "total_item_dollars":[total_item_dollars]

    })

    try:

        X = scaler.transform(X)

        prediction = model.predict(X)[0]

        probability = model.predict_proba(X)[0]

        confidence = probability[prediction] * 100

        if prediction == 1:

            status = "FLAGGED"

            css = "flag"

        else:

            status = "NORMAL"

            css = "normal"

        st.markdown(f"""
        <div class="result-card">

        <h3>Prediction Result</h3>

        <div class="{css}">
        {status}
        </div>

        <br>

        <b>Confidence :</b> {confidence:.2f}%

        </div>
        """, unsafe_allow_html=True)

        st.divider()

        report = pd.DataFrame({

            "Feature":[
                "Invoice Quantity",
                "Invoice Dollars",
                "Freight",
                "Days To Pay",
                "Total Brand",
                "Total Item Quantity",
                "Total Item Dollars",
                "Prediction",
                "Confidence"
            ],

            "Value":[
                invoice_quantity,
                invoice_dollars,
                freight,
                days_to_pay,
                total_brand,
                total_item_quantity,
                total_item_dollars,
                status,
                f"{confidence:.2f}%"
            ]

        })

        st.subheader("Prediction Summary")

        st.dataframe(
            report,
            hide_index=True,
            use_container_width=True
        )

        csv = report.to_csv(index=False)

        st.download_button(
            "Download Report",
            csv,
            "invoice_flagging_report.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(e)