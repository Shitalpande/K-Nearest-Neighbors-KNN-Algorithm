import streamlit as st
import pickle
import pandas as pd

# ---------------------------------------------------------
# Page Config & Centered Layout Setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Easy Diabetes Health Check",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Modern, Centered Custom CSS
# ---------------------------------------------------------
st.markdown("""
    <style>
    /* Center and constrain main layout width */
    .main .block-container {
        max-width: 720px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        margin: 0 auto;
        text-align: center;
    }
    
    /* Center align all header texts */
    h1, h2, h3, h4, p, label {
        text-align: center !important;
    }

    /* Force Streamlit select boxes and labels to align center */
    div[data-baseweb="select"] {
        text-align: center;
    }
    .stSelectbox label {
        width: 100%;
        text-align: center !important;
        font-weight: 600;
        font-size: 15px;
    }

    /* Modern action button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0072ff 0%, #00c6ff 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 25px;
        border: none;
        padding: 0.75rem 2.5rem;
        box-shadow: 0px 4px 15px rgba(0, 114, 255, 0.3);
        transition: all 0.3s ease;
        margin: 1.5rem auto 0 auto;
        display: block;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0px 6px 20px rgba(0, 114, 255, 0.4);
    }

    /* Centered output cards */
    .risk-card {
        padding: 1.8rem;
        border-radius: 16px;
        margin-top: 1.5rem;
        text-align: center;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Trained Machine Learning Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    st.error("⚠️ Could not load the model file. Please ensure `model.pkl` is in the same folder.")
    st.stop()

# ---------------------------------------------------------
# Centered App Title & Introduction
# ---------------------------------------------------------
st.markdown("<h1>🩺 Diabetes Health Risk Check</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='color: #555; font-size: 17px; margin-bottom: 2rem;'>"
    "Answer a few simple questions below to estimate diabetes health risk in seconds."
    "</p>", 
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------------------------------
# Categorical Mappings (Human-friendly labels -> Model Inputs)
# ---------------------------------------------------------
pregnancies_opts = {
    "No Pregnancies": 0,
    "1 or 2 Pregnancies": 1,
    "3 to 5 Pregnancies": 4,
    "6 or More Pregnancies": 7
}

glucose_opts = {
    "Normal (Fasting under 100 mg/dL)": 85,
    "Slightly Elevated / Borderline": 115,
    "High Glucose Level": 140,
    "Very High Glucose Level": 180
}

bp_opts = {
    "Normal Blood Pressure": 70,
    "Slightly Elevated Blood Pressure": 85,
    "High Blood Pressure (Stage 1)": 95,
    "Very High Blood Pressure (Stage 2)": 110
}

skin_opts = {
    "Thin Skin Fold": 10,
    "Average / Normal": 20,
    "Thicker Skin Fold": 35,
    "Very Thick Skin Fold": 45
}

insulin_opts = {
    "Normal Insulin Levels": 85,
    "Slightly High Insulin": 200,
    "High Insulin": 300,
    "Very High Insulin": 450
}

bmi_opts = {
    "Underweight": 17.5,
    "Normal / Healthy Weight": 22.5,
    "Slightly Overweight": 27.5,
    "Moderately Overweight": 32.5,
    "Significantly Overweight": 38.0
}

dpf_opts = {
    "No Known Family History": 0.20,
    "Distant Relatives (Cousins/Uncles)": 0.47,
    "Close Family (Parents/Siblings)": 0.85,
    "Strong Multi-Generational History": 1.30
}

age_opts = {
    "Young Adult (Under 30)": 25,
    "Adult (30 to 39)": 34,
    "Middle-Aged (40 to 49)": 44,
    "Senior (50+)": 55
}

# ---------------------------------------------------------
# Centered Two-Column Selection Form
# ---------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    preg_choice = st.selectbox("Pregnancy History", list(pregnancies_opts.keys()))
    glucose_choice = st.selectbox("Blood Sugar Level", list(glucose_opts.keys()), index=0)
    bp_choice = st.selectbox("Blood Pressure Level", list(bp_opts.keys()))
    skin_choice = st.selectbox("Triceps Skin Thickness", list(skin_opts.keys()), index=1)

with col2:
    insulin_choice = st.selectbox("Insulin Level", list(insulin_opts.keys()))
    bmi_choice = st.selectbox("Body Weight Status", list(bmi_opts.keys()), index=1)
    dpf_choice = st.selectbox("Family History of Diabetes", list(dpf_opts.keys()))
    age_choice = st.selectbox("Age Range", list(age_opts.keys()))

st.divider()

# ---------------------------------------------------------
# Prediction Logic & Result Presentation
# ---------------------------------------------------------
if st.button("Check My Risk Now", type="primary", use_container_width=True):
    # Prepare inputs matching exact model feature names
    input_data = pd.DataFrame([[
        pregnancies_opts[preg_choice],
        glucose_opts[glucose_choice],
        bp_opts[bp_choice],
        skin_opts[skin_choice],
        insulin_opts[insulin_choice],
        bmi_opts[bmi_choice],
        dpf_opts[dpf_choice],
        age_opts[age_choice]
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    # Make prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else None

    st.markdown("### 📋 Assessment Summary")

    if prediction == 1:
        st.markdown(
            """
            <div style="background-color: #fff2f0; border: 2px solid #ff4d4f;" class="risk-card">
                <h2 style="color: #cf1322; margin-bottom: 10px;">⚠️ Higher Risk Detected</h2>
                <p style="color: #434343; font-size: 16px; margin: 0;">
                    Based on the answers provided, your profile shows indicators commonly associated with diabetes. 
                    <strong>We recommend speaking with a healthcare professional for a formal evaluation.</strong>
                </p>
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div style="background-color: #f6ffed; border: 2px solid #52c41a;" class="risk-card">
                <h2 style="color: #389e0d; margin-bottom: 10px;">✅ Low Risk Detected</h2>
                <p style="color: #434343; font-size: 16px; margin: 0;">
                    Based on the answers provided, your profile falls within normal expected health parameters. 
                    Continue maintaining a healthy lifestyle!
                </p>
            </div>
            """, 
            unsafe_allow_html=True
        )

    # Optional confidence breakdown
    if probabilities is not None:
        confidence = max(probabilities) * 100
        st.write("")
        st.markdown(
            f"<p style='color: #777; font-size: 14px;'>Assessment Confidence: <strong>{confidence:.1f}%</strong></p>", 
            unsafe_allow_html=True
        )
