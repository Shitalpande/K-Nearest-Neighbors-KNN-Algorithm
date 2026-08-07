import streamlit as st
import pickle
import pandas as pd

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Analyzer",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Modern CSS Styling & Centered Card Layout
# ---------------------------------------------------------
st.markdown("""
    <style>
    /* Global Page Styling */
    .main {
        background-color: #f8fafc;
    }
    
    /* Center and constrain container */
    .main .block-container {
        max-width: 720px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        margin: 0 auto;
    }

    /* Card Wrapper */
    .card-container {
        background-color: #ffffff;
        border-radius: 20px;
        padding: 2.5rem 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.01);
        border: 1px solid #e2e8f0;
        margin-bottom: 2rem;
    }

    /* Centered Headers */
    .app-header {
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .app-header h1 {
        color: #0f172a;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .app-header p {
        color: #64748b;
        font-size: 1.05rem;
        line-height: 1.5;
    }

    /* Center Streamlit Select Box Content */
    div[data-baseweb="select"] {
        text-align: center;
    }
    .stSelectbox label {
        width: 100%;
        text-align: center !important;
        font-weight: 600 !important;
        color: #334155 !important;
        font-size: 0.95rem !important;
        margin-bottom: 0.3rem !important;
    }

    /* Custom Primary Action Button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: 700;
        border-radius: 12px;
        border: none;
        padding: 0.85rem 2.5rem;
        box-shadow: 0 4px 14px 0 rgba(37, 99, 235, 0.39);
        transition: all 0.2s ease-in-out;
        margin: 1.5rem auto 0 auto;
        display: block;
        width: 100%;
    }
    
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        box-shadow: 0 6px 20px 0 rgba(37, 99, 235, 0.5);
        transform: translateY(-1px);
    }

    /* Result Badges */
    .result-card {
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin-top: 1.5rem;
        animation: fadeIn 0.5s ease-in-out;
    }
    
    .high-risk {
        background-color: #fef2f2;
        border: 2px solid #fca5a5;
    }
    
    .low-risk {
        background-color: #f0fdf4;
        border: 2px solid #86efac;
    }

    .result-title {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .result-desc {
        font-size: 1rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    st.error("⚠️ Could not load `model.pkl`. Please verify the file is in the directory.")
    st.stop()

# ---------------------------------------------------------
# Categorical Mapping Setup
# ---------------------------------------------------------
pregnancies_opts = {
    "No Pregnancies": 0,
    "1 or 2 Pregnancies": 1,
    "3 to 5 Pregnancies": 4,
    "6 or More Pregnancies": 7
}

glucose_opts = {
    "Normal Range": 85,
    "Slightly Elevated / Borderline": 115,
    "High Range": 140,
    "Very High Range": 180
}

bp_opts = {
    "Normal Blood Pressure": 70,
    "Slightly Elevated": 85,
    "High Blood Pressure (Stage 1)": 95,
    "Very High (Stage 2)": 110
}

skin_opts = {
    "Thin Fold": 10,
    "Average / Healthy": 20,
    "Thicker Fold": 35,
    "Very Thick Fold": 45
}

insulin_opts = {
    "Normal Insulin": 85,
    "Slightly High": 200,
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
    "No Family History": 0.20,
    "Distant Relatives": 0.47,
    "Close Family (Parents/Siblings)": 0.85,
    "Strong Family History": 1.30
}

age_opts = {
    "Young Adult (< 30 yrs)": 25,
    "Adult (30 - 39 yrs)": 34,
    "Middle-Aged (40 - 49 yrs)": 44,
    "Senior (50+ yrs)": 55
}

# ---------------------------------------------------------
# UI Card Layout
# ---------------------------------------------------------
st.markdown("""
    <div class="app-header">
        <h1>🩺 Health Risk Check</h1>
        <p>Select your health categories below for an instant assessment.</p>
    </div>
""", unsafe_allow_html=True)

# Main Form Card
with st.container():
    col1, col2 = st.columns(2, gap="large")

    with col1:
        preg_choice = st.selectbox("Pregnancy History", list(pregnancies_opts.keys()))
        glucose_choice = st.selectbox("Blood Sugar Level", list(glucose_opts.keys()), index=0)
        bp_choice = st.selectbox("Blood Pressure", list(bp_opts.keys()))
        skin_choice = st.selectbox("Skin Fold Thickness", list(skin_opts.keys()), index=1)

    with col2:
        insulin_choice = st.selectbox("Insulin Level", list(insulin_opts.keys()))
        bmi_choice = st.selectbox("Body Weight Category", list(bmi_opts.keys()), index=1)
        dpf_choice = st.selectbox("Family History", list(dpf_opts.keys()))
        age_choice = st.selectbox("Age Bracket", list(age_opts.keys()))

    # Action Button
    submit = st.button("Check My Risk Profile", type="primary")

# ---------------------------------------------------------
# Prediction & Display Logic
# ---------------------------------------------------------
if submit:
    # Build dataframe for prediction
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

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else None

    # Render Styled Output Cards
    if prediction == 1:
        st.markdown(
            """
            <div class="result-card high-risk">
                <div class="result-title" style="color: #991b1b;">⚠️ Elevated Diabetes Risk</div>
                <div class="result-desc">
                    Your profile shows health indicators commonly associated with diabetes. 
                    <br><strong>Consider consulting a healthcare provider for a clinical checkup.</strong>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="result-card low-risk">
                <div class="result-title" style="color: #166534;">✅ Low Diabetes Risk</div>
                <div class="result-desc">
                    Your selected choices place you within standard healthy parameters. 
                    <br>Keep maintaining a balanced lifestyle!
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )

    # Confidence Rating Subtext
    if probabilities is not None:
        confidence = max(probabilities) * 100
        st.markdown(
            f"<p style='text-align: center; color: #94a3b8; font-size: 0.85rem; margin-top: 1rem;'>"
            f"Model Evaluation Confidence: <strong>{confidence:.1f}%</strong>"
            f"</p>", 
            unsafe_allow_html=True
        )
