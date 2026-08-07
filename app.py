import streamlit as st
import pickle
import pandas as pd

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Custom Styling (CSS for centered & modern layout)
# ---------------------------------------------------------
st.markdown("""
    <style>
    /* Center main container and limit max width */
    .main .block-container {
        max-width: 720px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        margin: 0 auto;
    }
    
    /* Center headers and subtext */
    h1, h2, h3, p {
        text-align: center !important;
    }

    /* Style drop-down select boxes to align center */
    div[data-baseweb="select"] {
        text-align: center;
    }

    /* Style label titles to be centered above inputs */
    .stSelectbox label, .stNumberInput label {
        width: 100% !important;
        text-align: center !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        color: #1e293b !important;
        margin-bottom: 0.2rem !important;
    }

    /* Style text input fields to align text inside in center */
    .stNumberInput input {
        text-align: center !important;
    }

    /* Primary button custom styling */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 50px;
        border: none;
        padding: 0.75rem 2.5rem;
        box-shadow: 0px 4px 15px rgba(2, 132, 199, 0.3);
        transition: all 0.3s ease;
        margin: 1.5rem auto 0 auto;
        display: block;
        width: 100%;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0px 6px 20px rgba(2, 132, 199, 0.4);
    }

    /* Card container for results */
    .result-card {
        padding: 1.8rem;
        border-radius: 16px;
        margin-top: 1.5rem;
        text-align: center;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Trained Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model.pkl: {e}")
    st.stop()

# ---------------------------------------------------------
# Header Section
# ---------------------------------------------------------
st.markdown("<h1>🩺 Diabetes Risk Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #64748b; font-size: 16px;'>Select the patient's health parameters below for an instant prediction.</p>", unsafe_allow_html=True)
st.divider()

# ---------------------------------------------------------
# PATIENT PROFILE SECTION (Mixed Categorical & Direct Inputs)
# ---------------------------------------------------------
st.markdown("<h3 style='margin-bottom: 1.5rem;'>📋 Patient Profile</h3>", unsafe_allow_html=True)

# Categorical mapping dictionaries for complex features
glucose_map = {
    "Normal (70 - 99 mg/dL)": 85,
    "Prediabetes (100 - 125 mg/dL)": 115,
    "High (126 - 160 mg/dL)": 140,
    "Very High (> 160 mg/dL)": 180
}

bp_map = {
    "Low / Normal (< 80 mmHg)": 70,
    "Elevated (80 - 89 mmHg)": 85,
    "High Stage 1 (90 - 99 mmHg)": 95,
    "High Stage 2 (100+ mmHg)": 110
}

skin_map = {
    "Thin (< 15 mm)": 10,
    "Normal (15 - 29 mm)": 20,
    "Thick (30 - 39 mm)": 35,
    "Very Thick (40+ mm)": 45
}

insulin_map = {
    "Normal (16 - 166 uIU/mL)": 85,
    "Slightly Elevated (167 - 250 uIU/mL)": 200,
    "High (251 - 400 uIU/mL)": 300,
    "Very High (> 400 uIU/mL)": 450
}

bmi_map = {
    "Underweight (< 18.5)": 17.5,
    "Normal Weight (18.5 - 24.9)": 22.0,
    "Overweight (25.0 - 29.9)": 27.5,
    "Obese Class I (30.0 - 34.9)": 32.5,
    "Obese Class II/III (35.0+)": 38.0
}

dpf_map = {
    "Low Family History": 0.20,
    "Moderate Family History": 0.47,
    "High Family History": 0.85,
    "Very High Family History": 1.30
}

# Centered layout grid with mixed inputs
c1, c2 = st.columns(2, gap="large")

with c1:
    # Direct In-Line Numerical Input
    pregnancies_val = st.number_input("Pregnancies (Count)", min_value=0, max_value=20, value=1, step=1)
    
    # Categorical Options
    glucose_choice = st.selectbox("Glucose Level", list(glucose_map.keys()), index=1)
    bp_choice = st.selectbox("Blood Pressure", list(bp_map.keys()), index=0)
    skin_choice = st.selectbox("Skin Thickness", list(skin_map.keys()), index=1)

with c2:
    # Categorical Options
    insulin_choice = st.selectbox("Insulin Level", list(insulin_map.keys()), index=0)
    bmi_choice = st.selectbox("BMI (Weight Status)", list(bmi_map.keys()), index=1)
    dpf_choice = st.selectbox("Diabetes Pedigree (Family History)", list(dpf_map.keys()), index=0)
    
    # Direct In-Line Numerical Input
    age_val = st.number_input("Age (Years)", min_value=1, max_value=120, value=30, step=1)

st.divider()

# ---------------------------------------------------------
# Prediction & Display Logic
# ---------------------------------------------------------
if st.button("🔍 Assess Diabetes Risk", type="primary", use_container_width=True):
    # Map mixed inputs into standard numerical features array
    input_df = pd.DataFrame([[
        pregnancies_val,
        glucose_map[glucose_choice],
        bp_map[bp_choice],
        skin_map[skin_choice],
        insulin_map[insulin_choice],
        bmi_map[bmi_choice],
        dpf_map[dpf_choice],
        age_val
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

    # Model prediction
    prediction = model.predict(input_df)[0]
    
    # Calculate probability if model supports it
    probabilities = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

    st.markdown("### 📊 Assessment Result")

    if prediction == 1:
        st.markdown(
            """
            <div style="background-color: #ffebe9; border: 2px solid #ff4d4f;" class="result-card">
                <h2 style="color: #cf1322; margin-bottom: 0px;">⚠️ High Risk of Diabetes</h2>
                <p style="color: #5c0011; margin-top: 5px;">The model indicates potential indicators for diabetes. Please consult a medical professional.</p>
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div style="background-color: #f6ffed; border: 2px solid #52c41a;" class="result-card">
                <h2 style="color: #389e0d; margin-bottom: 0px;">✅ Low Risk of Diabetes</h2>
                <p style="color: #135200; margin-top: 5px;">The model indicates parameters within expected normal ranges.</p>
            </div>
            """, 
            unsafe_allow_html=True
        )

    # Show confidence score
    if probabilities is not None:
        confidence = max(probabilities) * 100
        st.write("")
        st.markdown(f"<p style='color: #64748b; font-size: 14px;'>Assessment Confidence: <strong>{confidence:.2f}%</strong></p>", unsafe_allow_html=True)
