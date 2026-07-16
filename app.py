import streamlit as st

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>

/* Main Padding */
.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

/* Title */
.title{
    font-size:40px;
    font-weight:700;
    color:var(--text-color);
}

/* Subtitle */
.subtitle{
    font-size:18px;
    color:var(--text-color);
    opacity:0.75;
}

/* Card */
.card{
    background-color:var(--secondary-background-color);
    color:var(--text-color);
    border:1px solid rgba(128,128,128,0.25);
    border-radius:12px;
    padding:25px;
    margin-bottom:20px;
}

/* Metric Card */
.metric{
    background-color:var(--secondary-background-color);
    color:var(--text-color);
    border:1px solid rgba(128,128,128,0.25);
    border-radius:12px;
    padding:20px;
    text-align:center;
}

/* Footer */
.footer{
    text-align:center;
    color:var(--text-color);
    opacity:0.6;
    margin-top:40px;
}

/* Remove top padding */
section.main > div{
    padding-top:1rem;
}

</style>
""", unsafe_allow_html=True)
# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Invoice Intelligence")

st.sidebar.success("AI Powered Invoice Analytics")

st.sidebar.info("""
Available Modules

• Freight Cost Prediction

• Invoice Flagging
""")

st.sidebar.markdown("---")

st.sidebar.write("Select any module from the sidebar.")

# -----------------------------
# Main Title
# -----------------------------
st.markdown(
    '<p class="title">📑 Invoice Intelligence</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI Powered Invoice Analytics Platform</p>',
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Welcome Card
# -----------------------------
st.container(border=True)

st.subheader("Welcome")

st.write("""
This application helps organizations automate invoice analysis using
Machine Learning.

Use the navigation menu on the left to access available modules.
""")
# -----------------------------
# Metrics
# -----------------------------
col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="metric">

    <h3>🚚</h3>

    <h4>Freight Cost Prediction</h4>

    Predict expected freight cost using purchase information.

    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="metric">

    <h3>🚩</h3>

    <h4>Invoice Flagging</h4>

    Detect suspicious invoices using AI.

    </div>
    """, unsafe_allow_html=True)

st.divider()

# -----------------------------
# Features
# -----------------------------
st.subheader("Platform Features")

c1, c2 = st.columns(2)

with c1:
    st.success("✔ Freight Cost Prediction")
    st.success("✔ Invoice Fraud Detection")
    st.success("✔ Machine Learning Models")

with c2:
    st.success("✔ CSV Report Download")
    st.success("✔ Professional Dashboard")
    st.success("✔ Fast Predictions")

st.divider()

# -----------------------------
# Instructions
# -----------------------------
st.subheader("How to Use")

st.markdown("""
1. Select a module from the left sidebar.

2. Enter invoice or purchase information.

3. Click the prediction button.

4. View prediction results.

5. Download the report if required.
""")

st.divider()

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    """
    <div class="footer">

    Invoice Intelligence

    Version 1.0

    Developed using Streamlit & Machine Learning

    </div>
    """,
    unsafe_allow_html=True
)