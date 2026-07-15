import streamlit as st
import pandas as pd
from joblib import load

# Load the trained model and preprocessing objects
model = load('model_random_forest.joblib')
scaler = load('scaler.joblib')
feature_columns = load('feature_columns.joblib')

# App title
st.title("Customer Churn Prediction")

# Customer Demographics
st.header("Customer Information")
gender = st.selectbox("Gender", ['Male', 'Female'])
senior_citizen = st.selectbox("Senior Citizen", ['No', 'Yes'])
partner = st.selectbox("Partner", ['No', 'Yes'])
dependents = st.selectbox("Dependents", ['No', 'Yes'])

# Service Information
st.header("Services")
phone_service = st.selectbox("Phone Service", ['No', 'Yes'])
multiple_lines = st.selectbox("Multiple Lines", ['No', 'Yes', 'No phone service'])
internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
online_security = st.selectbox("Online Security", ['No', 'Yes', 'No internet service'])
online_backup = st.selectbox("Online Backup", ['No', 'Yes', 'No internet service'])
device_protection = st.selectbox("Device Protection", ['No', 'Yes', 'No internet service'])
tech_support = st.selectbox("Tech Support", ['No', 'Yes', 'No internet service'])
streaming_tv = st.selectbox("Streaming TV", ['No', 'Yes', 'No internet service'])
streaming_movies = st.selectbox("Streaming Movies", ['No', 'Yes', 'No internet service'])

# Account Information
st.header("Account Details")
contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
paperless_billing = st.selectbox("Paperless Billing", ['No', 'Yes'])
payment_method = st.selectbox("Payment Method", ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)

# Predict button
if st.button("Predict Churn"):
    # Step 1: Create input dataframe
    input_data = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [1 if senior_citizen == 'Yes' else 0],
        'Partner': [partner],
        'Dependents': [dependents],
        'tenure': [tenure],
        'PhoneService': [phone_service],
        'MultipleLines': [multiple_lines],
        'InternetService': [internet_service],
        'OnlineSecurity': [online_security],
        'OnlineBackup': [online_backup],
        'DeviceProtection': [device_protection],
        'TechSupport': [tech_support],
        'StreamingTV': [streaming_tv],
        'StreamingMovies': [streaming_movies],
        'Contract': [contract],
        'PaperlessBilling': [paperless_billing],
        'PaymentMethod': [payment_method],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges]
    })
    
    # Step 2: Create dummy variables
    input_dummies = pd.get_dummies(input_data)
    
    # Step 3: Add missing columns with 0 values
    for col in feature_columns:
        if col not in input_dummies.columns:
            input_dummies[col] = 0
    
    # Step 4: Reorder columns to match training data
    input_dummies = input_dummies[feature_columns]
    
    # Step 5: Scale the input
    input_scaled = scaler.transform(input_dummies)
    
    # Step 6: Make prediction
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)
    
    # Step 7: Display results
    st.subheader("Prediction Result")
    if prediction[0] == 0:
        st.success("This customer will likely STAY")
    else:
        st.error("This customer will likely CHURN")
    
    st.write(f"Stay Probability: {prediction_proba[0][0]*100:.1f}%")
    st.write(f"Churn Probability: {prediction_proba[0][1]*100:.1f}%")

# python -m streamlit run churn_app.py