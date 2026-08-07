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

    /* Style select boxes to align center */
    div[data-baseweb="select"] {
        text-align: center;
    }

    /* Style select labels to align center */
    .stSelectbox label, .stNumberInput label {
        width: 100% !important;
        text-align: center !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        color: #1e293b !important;
        margin-bottom: 0.2rem !important;
    }

    /* Center text inside number inputs */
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
st.markdown("<p style='color: #64748b; font-size: 16px;'>Select the patient's health parameters from the options below for an instant prediction.</p>", unsafe_allow_html=True)
st.divider()

# ---------------------------------------------------------
# UPDATED SECTION: Patient Profile (Centered Categorical Choices & Inline Values)
# ---------------------------------------------------------
st.markdown("<h3 style='margin-bottom: 1.5rem;'>📋 Patient Profile</h3>", unsafe_allow_html=True)

# Categorical Display Mappings -> Converted to Numerical Values for Model
pregnancies_map = {
    "None (0)": 0,
    "1 - 2 Pregnancies": 1,
    "3 - 5 Pregnancies": 4,
    "6+ Pregnancies": 7
}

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

age_map = {
    "Young Adult (20 - 29 yrs)": 25,
    "Adult (30 - 39 yrs)": 34,
    "Middle-Aged (40 - 49 yrs)": 44,
    "Senior (50+ yrs)": 55
}

# Layout Grid: Options displaying categorical labels instead of raw numbers
c1, c2 = st.columns(2, gap="large")

with c1:
    preg_choice = st.selectbox("Pregnancies", list(pregnancies_map.keys()), index=0)
    glucose_choice = st.selectbox("Glucose Level", list(glucose_map.keys()), index=1)
    bp_choice = st.selectbox("Blood Pressure", list(bp_map.keys()), index=0)
    skin_choice = st.selectbox("Skin Thickness", list(skin_map.keys()), index=1)

with c2:
    insulin_choice = st.selectbox("Insulin Level", list(insulin_map.keys()), index=0)
    bmi_choice = st.selectbox("BMI (Weight Status)", list(bmi_map.keys()), index=1)
    dpf_choice = st.selectbox("Diabetes Pedigree (Family History)", list(dpf_map.keys()), index=0)
    age_choice = st.selectbox("Age Group", list(age_map.keys()), index=0)

st.divider()

# ---------------------------------------------------------
# Prediction & Display Logic
# ---------------------------------------------------------
if st.button("🔍 Assess Diabetes Risk", type="primary", use_container_width=True):
    # Construct feature matrix matching model input requirements
    input_df = pd.DataFrame([[
        pregnancies_map[preg_choice],
        glucose_map[glucose_choice],
        bp_map[bp_choice],
        skin_map[skin_choice],
        insulin_map[insulin_choice],
        bmi_map[bmi_choice],
        dpf_map[dpf_choice],
        age_map[age_choice]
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
    
    # Calculate probability score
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

    # Display confidence score
    if probabilities is not None:
        confidence = max(probabilities) * 100
        st.write("")
        st.markdown(f"<p style='color: #64748b; font-size: 14px;'>Assessment Confidence: <strong>{confidence:.2f}%</strong></p>", unsafe_allow_html=True)
