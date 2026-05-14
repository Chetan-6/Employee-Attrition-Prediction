import streamlit as st
from predict import predict_attrition

st.title("Employee Attrition Prediction")

st.write("Fill details:")

age = st.slider("Age", 18, 60)
monthly_income = st.number_input("Monthly Income", value=3000)
job_satisfaction = st.slider("Job Satisfaction", 1, 4)
years_at_company = st.slider("Years at Company", 0, 40)

if st.button("Predict"):

    # ⚠️ Dummy example (you MUST match training features later)
    input_data = [age, monthly_income, job_satisfaction, years_at_company]

    try:
        result = predict_attrition(input_data)

        if result == 1:
            st.error("⚠️ Employee likely to leave")
        else:
            st.success("✅ Employee likely to stay")

    except Exception as e:
        st.error(f"Error: {e}")