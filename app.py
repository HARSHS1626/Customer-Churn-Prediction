import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from src.data_loader import load_data, clean_data
from src.preprocessing import preprocess, apply_smote
from src.model import train_all_models, tune_best_model

# ── Page config ──────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)
# ── Custom CSS — Dark theme with hover effects ────────
st.markdown("""
<style>
/* Main background */
.stApp {
    background-color: #0E1117;
    color: #FAFAFA;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #30363D;
}

/* Sidebar text */
[data-testid="stSidebar"] label {
    color: #C9D1D9 !important;
}

/* Input widgets */
.stSelectbox > div > div,
.stSlider > div {
    background-color: #21262D !important;
    border: 1px solid #30363D !important;
    border-radius: 8px !important;
    color: #FAFAFA !important;
}

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #185FA5, #0C447C);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-size: 16px;
    font-weight: 600;
    width: 100%;
    cursor: pointer;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(24, 95, 165, 0.4);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #2171C7, #185FA5);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(24, 95, 165, 0.6);
}

.stButton > button:active {
    transform: translateY(0px);
}

/* Metric cards */
[data-testid="metric-container"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 16px;
    transition: all 0.3s ease;
}

[data-testid="metric-container"]:hover {
    border-color: #185FA5;
    box-shadow: 0 4px 15px rgba(24, 95, 165, 0.3);
    transform: translateY(-2px);
}

/* Success box */
.stSuccess {
    background-color: #0F2A1A !important;
    border: 1px solid #1D9E75 !important;
    border-radius: 10px !important;
}

/* Error box */
.stError {
    background-color: #2A0F0F !important;
    border: 1px solid #A32D2D !important;
    border-radius: 10px !important;
}

/* Warning box */
.stWarning {
    background-color: #2A1F0F !important;
    border: 1px solid #854F0B !important;
    border-radius: 10px !important;
}

/* Info box */
.stInfo {
    background-color: #0F1A2A !important;
    border: 1px solid #185FA5 !important;
    border-radius: 10px !important;
}

/* Divider */
hr {
    border-color: #30363D !important;
}

/* Title */
h1 {
    color: #58A6FF !important;
    font-weight: 700 !important;
}

h2, h3 {
    color: #C9D1D9 !important;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #185FA5, #58A6FF);
    border-radius: 10px;
}

/* Reason cards hover */
.reason-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 6px 0;
    transition: all 0.2s ease;
}

.reason-card:hover {
    border-color: #58A6FF;
    background: #1C2128;
    transform: translateX(4px);
}
</style>
""", unsafe_allow_html=True)

# ── Load model and scaler ────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('models/model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

model, scaler = load_model()

# ── Title ────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.caption("Enter customer details → Get churn risk + reasons instantly")

st.divider()

# ── Sidebar — Customer Input Form ───────────────────
st.sidebar.header("Customer Details")

gender           = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior           = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner          = st.sidebar.selectbox("Has Partner?", ["Yes", "No"])
dependents       = st.sidebar.selectbox("Has Dependents?", ["Yes", "No"])
tenure           = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone_service    = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines   = st.sidebar.selectbox("Multiple Lines",
                    ["Yes", "No", "No phone service"])
internet_service = st.sidebar.selectbox("Internet Service",
                    ["DSL", "Fiber optic", "No"])
online_security  = st.sidebar.selectbox("Online Security",
                    ["Yes", "No", "No internet service"])
online_backup    = st.sidebar.selectbox("Online Backup",
                    ["Yes", "No", "No internet service"])
device_protection= st.sidebar.selectbox("Device Protection",
                    ["Yes", "No", "No internet service"])
tech_support     = st.sidebar.selectbox("Tech Support",
                    ["Yes", "No", "No internet service"])
streaming_tv     = st.sidebar.selectbox("Streaming TV",
                    ["Yes", "No", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies",
                    ["Yes", "No", "No internet service"])
contract         = st.sidebar.selectbox("Contract Type",
                    ["Month-to-month", "One year", "Two year"])
paperless        = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment_method   = st.sidebar.selectbox("Payment Method",
                    ["Electronic check", "Mailed check",
                     "Bank transfer (automatic)",
                     "Credit card (automatic)"])
monthly_charges  = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
total_charges    = st.sidebar.slider("Total Charges ($)", 0.0, 9000.0,
                                      float(tenure * monthly_charges))

# ── Build input dataframe ────────────────────────────
def build_input():
    data = {
        'gender'           : 1 if gender == 'Male' else 0,
        'SeniorCitizen'    : 1 if senior == 'Yes' else 0,
        'Partner'          : 1 if partner == 'Yes' else 0,
        'Dependents'       : 1 if dependents == 'Yes' else 0,
        'tenure'           : tenure,
        'PhoneService'     : 1 if phone_service == 'Yes' else 0,
        'MultipleLines'    : 1 if multiple_lines == 'Yes' else 0,
        'OnlineSecurity'   : 1 if online_security == 'Yes' else 0,
        'OnlineBackup'     : 1 if online_backup == 'Yes' else 0,
        'DeviceProtection' : 1 if device_protection == 'Yes' else 0,
        'TechSupport'      : 1 if tech_support == 'Yes' else 0,
        'StreamingTV'      : 1 if streaming_tv == 'Yes' else 0,
        'StreamingMovies'  : 1 if streaming_movies == 'Yes' else 0,
        'PaperlessBilling' : 1 if paperless == 'Yes' else 0,
        'MonthlyCharges'   : monthly_charges,
        'TotalCharges'     : total_charges,
        # Internet Service
        'InternetService_Fiber optic': 1 if internet_service == 'Fiber optic' else 0,
        'InternetService_No'         : 1 if internet_service == 'No' else 0,
        # Contract
        'Contract_One year'  : 1 if contract == 'One year' else 0,
        'Contract_Two year'  : 1 if contract == 'Two year' else 0,
        # Payment Method
        'PaymentMethod_Credit card (automatic)' : 1 if payment_method == 'Credit card (automatic)' else 0,
        'PaymentMethod_Electronic check'        : 1 if payment_method == 'Electronic check' else 0,
        'PaymentMethod_Mailed check'            : 1 if payment_method == 'Mailed check' else 0,
    }
    return pd.DataFrame([data])

# ── Predict button ───────────────────────────────────
predict_btn = st.sidebar.button("🔍 Predict Churn", type="primary")

# ── Main page ────────────────────────────────────────
col1, col2 = st.columns(2)

if predict_btn:
    input_df = build_input()

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    # ── Result ───────────────────────────────────────
    with col1:
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(f"🔴 HIGH CHURN RISK — {round(probability*100, 1)}%")
            st.warning("This customer is likely to leave. Take action now.")
        else:
            st.success(f"🟢 LOW CHURN RISK — {round(probability*100, 1)}%")
            st.info("This customer is likely to stay.")

        # Probability bar
        st.metric("Churn Probability", f"{round(probability*100,1)}%")
        st.progress(float(probability))

    # ── SHAP explanation ─────────────────────────────
    with col2:
        st.subheader("Why? — Top Reasons")

        try:
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_scaled)

            feature_names = list(input_df.columns)
            shap_vals     = shap_values[0]

            # Top 5 reasons
            top_idx = np.abs(shap_vals).argsort()[::-1][:5]

            for idx in top_idx:
                fname = feature_names[idx]
                fval  = shap_vals[idx]
                arrow = "⬆️ increases churn" if fval > 0 else "⬇️ reduces churn"
                color = "🔴" if fval > 0 else "🟢"
                st.write(f"{color} **{fname}** → {arrow} ({round(fval, 3)})")

        except Exception as e:
            st.write("SHAP explanation not available for this model type.")

    st.divider()

    # ── Customer summary ─────────────────────────────
    st.subheader("Customer Summary")
    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric("Tenure", f"{tenure} months")
        st.metric("Contract", contract)

    with summary_col2:
        st.metric("Monthly Charges", f"${monthly_charges}")
        st.metric("Internet Service", internet_service)

    with summary_col3:
        st.metric("Total Charges", f"${total_charges}")
        st.metric("Tech Support", tech_support)

else:
    with col1:
        st.info("👈 Fill in customer details on the left and click **Predict Churn**")

    with col2:
        st.subheader("How it works")
        st.write("1. Fill customer details in sidebar")
        st.write("2. Click Predict Churn button")
        st.write("3. See churn risk percentage")
        st.write("4. See top reasons driving the prediction")
        st.write("5. Take action to retain the customer")

    st