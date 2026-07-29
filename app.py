import streamlit as st
import joblib
import numpy as np

# Save කරගත් Model එක සහ Scaler එක Load කරගැනීම
model = joblib.load('cannabis_model.pkl')
scaler = joblib.load('scaler.pkl')

# Web Page එකේ Title එක සහ Design එක සැකසීම
st.set_page_config(page_title="Cannabis Risk Predictor", layout="centered")
st.title("🌿 Cannabis Abuse Risk Prediction App")
st.write("පුද්ගලයාගේ විස්තර ඇතුළත් කර Cannabis භාවිතයේ අවදානම (Risk Level) ගණනය කරන්න.")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Demographic Information")
    
    # Age Mapping
    age_option = st.selectbox("Age Range", [
        "18 - 24", "25 - 34", "35 - 44", "45 - 54", "55 - 64", "65+"
    ])
    age_dict = {
        "18 - 24": -0.95197, "25 - 34": -0.07854, "35 - 44": 0.49788,
        "45 - 54": 1.16365, "55 - 64": 1.82213, "65+": 2.59171
    }
    age_val = age_dict[age_option]

    # Gender Mapping
    gender_option = st.selectbox("Gender", ["Male", "Female"])
    gender_val = 0.48246 if gender_option == "Male" else -0.48246

    # Education Mapping
    edu_option = st.selectbox("Education Level", [
        "Left school before 16", "Left school at 16", "Left school at 17",
        "Left school at 18", "Some College / University", "Professional Diploma / Certificate",
        "University Degree", "Master's Degree", "Doctorate Degree"
    ])
    edu_dict = {
        "Left school before 16": -2.43591, "Left school at 16": -1.73790, "Left school at 17": -1.43719,
        "Left school at 18": -1.21970, "Some College / University": -0.61113, "Professional Diploma / Certificate": -0.05921,
        "University Degree": 0.45468, "Master's Degree": 1.16365, "Doctorate Degree": 1.98437
    }
    edu_val = edu_dict[edu_option]

    # Country Mapping
    country_option = st.selectbox("Country", ["UK", "USA", "USA/Other", "Canada", "Australia", "Other", "Republic of Ireland"])
    country_dict = {
        "UK": 0.96082, "USA": -0.09515, "Canada": -0.57009, 
        "Australia": -0.28519, "Other": -0.46841, "Republic of Ireland": 0.21128, "USA/Other": 0.24069
    }
    country_val = country_dict[country_option]

    # Ethnicity Mapping
    eth_option = st.selectbox("Ethnicity", ["White", "Black", "Asian", "Mixed-White/Black", "Mixed-White/Asian", "Other"])
    eth_dict = {
        "White": -0.31685, "Black": -0.50208, "Asian": 0.12600,
        "Mixed-White/Black": -0.22166, "Mixed-White/Asian": 0.11440, "Other": 1.90725
    }
    eth_val = eth_dict[eth_option]

with col2:
    st.subheader("🧠 Personality Traits (Scores)")
    st.caption("ගණන් Range එක: -3.5 සිට +3.5 දක්වා")
    
    nscore = st.slider("Neuroticism (Nscore)", -3.5, 3.5, 0.0, 0.1)
    escore = st.slider("Extraversion (Escore)", -3.5, 3.5, 0.0, 0.1)
    oscore = st.slider("Openness (Oscore)", -3.5, 3.5, 0.0, 0.1)
    ascore = st.slider("Agreeableness (Ascore)", -3.5, 3.5, 0.0, 0.1)
    cscore = st.slider("Conscientiousness (Cscore)", -3.5, 3.5, 0.0, 0.1)
    impulsive = st.slider("Impulsiveness", -3.5, 3.5, 0.0, 0.1)
    ss = st.slider("Sensation Seeking (SS)", -3.5, 3.5, 0.0, 0.1)

st.markdown("---")

# Predict Button එක ඔබන විට සිදුවන දේ
if st.button("🔍 Predict Risk Level", use_container_width=True):
    # Form එකේ දත්ත එකතු කර Array එකක් සෑදීම
    inputs = np.array([[age_val, gender_val, edu_val, country_val, eth_val,
                        nscore, escore, oscore, ascore, cscore, impulsive, ss]])
    
    # Model එකෙන් Prediction එක ලබා ගැනීම
    prediction = model.predict(inputs)[0]
    probability = model.predict_proba(inputs)[0][1]

    st.subheader("📊 Output Result:")
    if prediction == 1:
        st.error(f"⚠️ **High Risk / Potential User** (සම්භාවිතාව: {probability*100:.1f}%)")
    else:
        st.success(f"✅ **Low Risk / Non-User** (සම්භාවිතාව: {(1-probability)*100:.1f}%)")