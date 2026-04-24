import streamlit as st
import pickle
import pandas as pd

# Page config
st.set_page_config(page_title="Disease Predictor", page_icon="🧠", layout="wide")

# Title
st.markdown("<h1 style='text-align: center;'>🧠 Early Disease Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Enter your health details to check disease risk</p>", unsafe_allow_html=True)

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.markdown("---")

# Create 2 columns
col1, col2 = st.columns(2)

with col1:
    preg = st.slider("Pregnancies", 0, 20, 1)
    glucose = st.slider("Glucose Level", 0, 200, 100)
    bp = st.slider("Blood Pressure", 0, 150, 70)
    skin = st.slider("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.slider("Insulin", 0, 900, 80)
    bmi = st.slider("BMI", 0.0, 70.0, 25.0)
    dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.slider("Age", 1, 100, 30)

st.markdown("---")

# Prediction button centered
if st.button("🔍 Predict Risk"):
    
    data = pd.DataFrame([[preg,glucose,bp,skin,insulin,bmi,dpf,age]],
        columns=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
    )

    data = scaler.transform(data)
    result = model.predict(data)

    st.markdown("## Result:")

    if result[0] == 1:
        st.error("⚠️ High Risk of Disease\n\nPlease consult a doctor and improve lifestyle.")
    else:
        st.success("✅ Low Risk of Disease\n\nKeep maintaining a healthy lifestyle!")

st.markdown("---")

# Footer
st.markdown("<p style='text-align:center;'>Made with ❤️ using Machine Learning</p>", unsafe_allow_html=True)