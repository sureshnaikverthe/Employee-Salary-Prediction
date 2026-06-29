import streamlit as st
import joblib
import numpy as np

# Title
st.title("Salary Prediction App")
st.divider()

st.write("With this app, you can estimate the salary of a company employee.")

# User Inputs
years = st.number_input("Enter the years at Company", value=1, step=1, min_value=0)
jobrate = st.number_input("Enter the Job Rate", value=3.5, step=0.5, min_value=0.0)

# Prediction Button
predict = st.button("Predict Salary")

# Load Model
model = joblib.load("linearmodel.pkl")

st.divider()

if predict:
    st.balloons()

    X = np.array([[years, jobrate]])

    prediction = model.predict(X)[0]

    st.success(f"Predicted Salary: ₹{prediction:,.2f}")

else:
    st.info("Please press the Predict Salary button.")