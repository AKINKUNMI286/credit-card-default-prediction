
import streamlit as st
import pandas as pd
import joblib
import os

# ==================================
# 1. LOCATE PROJECT FOLDER
# ==================================

import streamlit as st
import pandas as pd
import joblib
import os

# ==================================
# 1. LOCATE PROJECT FOLDER
# ==================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================================
# 2. LOAD TRAINED MODEL AND FEATURES
# ==================================

model = joblib.load(
    os.path.join(BASE_DIR, "gradient_boosting_model.pkl")
)

feature_names = joblib.load(
    os.path.join(BASE_DIR, "model_features.pkl")
)

# ==================================
# 3. APPLICATION TITLE
# ==================================

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Default Prediction")

st.write(
    "Welcome! This application predicts whether "
    "a customer may default on credit card payment."
)

st.divider()

# ==================================
# 4. CUSTOMER INFORMATION FORM
# ==================================

st.header("Customer Information")

with st.form("customer_form"):

    st.subheader("Basic Customer Details")

    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    education = st.selectbox(
        "Education",
        [
            "Graduate School",
            "University",
            "High School",
            "Others"
        ]
    )

    marriage = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Others"]
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    # ==================================
    # 5. REPAYMENT STATUS
    # ==================================

    st.subheader("Repayment Status")

    pay_values = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    pay_0 = st.selectbox(
        "PAY_0 - Most Recent Month",
        pay_values
    )

    pay_2 = st.selectbox(
        "PAY_2 - Previous 2 Months",
        pay_values
    )

    pay_3 = st.selectbox(
        "PAY_3 - Previous 3 Months",
        pay_values
    )

    pay_4 = st.selectbox(
        "PAY_4 - Previous 4 Months",
        pay_values
    )

    pay_5 = st.selectbox(
        "PAY_5 - Previous 5 Months",
        pay_values
    )

    pay_6 = st.selectbox(
        "PAY_6 - Previous 6 Months",
        pay_values
    )

    # ==================================
    # 6. BILL AMOUNTS
    # ==================================

    st.subheader("Bill Amounts")

    bill_amt1 = st.number_input("Bill Amount 1", value=0)
    bill_amt2 = st.number_input("Bill Amount 2", value=0)
    bill_amt3 = st.number_input("Bill Amount 3", value=0)
    bill_amt4 = st.number_input("Bill Amount 4", value=0)
    bill_amt5 = st.number_input("Bill Amount 5", value=0)
    bill_amt6 = st.number_input("Bill Amount 6", value=0)

    # ==================================
    # 7. PREVIOUS PAYMENT AMOUNTS
    # ==================================

    st.subheader("Previous Payment Amounts")

    pay_amt1 = st.number_input("Payment Amount 1", value=0)
    pay_amt2 = st.number_input("Payment Amount 2", value=0)
    pay_amt3 = st.number_input("Payment Amount 3", value=0)
    pay_amt4 = st.number_input("Payment Amount 4", value=0)
    pay_amt5 = st.number_input("Payment Amount 5", value=0)
    pay_amt6 = st.number_input("Payment Amount 6", value=0)

    # ==================================
    # 8. PREDICTION BUTTON
    # ==================================

    predict_button = st.form_submit_button("Predict")

# ==================================
# 9. MAKE PREDICTION
# ==================================

if predict_button:

    customer_data = {
        "LIMIT_BAL": limit_bal,
        "AGE": age,

        "PAY_0": pay_0,
        "PAY_2": pay_2,
        "PAY_3": pay_3,
        "PAY_4": pay_4,
        "PAY_5": pay_5,
        "PAY_6": pay_6,

        "BILL_AMT1": bill_amt1,
        "BILL_AMT2": bill_amt2,
        "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4,
        "BILL_AMT5": bill_amt5,
        "BILL_AMT6": bill_amt6,

        "PAY_AMT1": pay_amt1,
        "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4,
        "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6,

        "SEX_2": 1 if sex == "Female" else 0,

        "EDUCATION_2": 1 if education == "University" else 0,
        "EDUCATION_3": 1 if education == "High School" else 0,
        "EDUCATION_4": 1 if education == "Others" else 0,

        "MARRIAGE_2": 1 if marriage == "Single" else 0,
        "MARRIAGE_3": 1 if marriage == "Others" else 0
    }

    input_df = pd.DataFrame([customer_data])

    # Arrange features in the original training order
    input_df = input_df[feature_names]

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # ==================================
    # 10. DISPLAY PREDICTION RESULT
    # ==================================

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "Customer may default on credit card payment."
        )
    else:
        st.success(
            "Customer may not default on credit card payment."
        )

    st.caption(
        "This prediction is an estimate from a machine-learning "
        "model, not a guarantee of future customer behaviour."
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================================
# 2. LOAD TRAINED MODEL AND FEATURES
# ==================================

model = joblib.load(
    os.path.join(BASE_DIR, "gradient_boosting_model.pkl")
)

feature_names = joblib.load(
    os.path.join(BASE_DIR, "model_features.pkl")
)

# ==================================
# 3. APPLICATION TITLE
# ==================================

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Default Prediction")

st.write(
    "Welcome! This application predicts whether "
    "a customer may default on credit card payment."
)

st.divider()

# ==================================
# 4. CUSTOMER INFORMATION FORM
# ==================================

st.header("Customer Information")

with st.form("customer_form"):

    st.subheader("Basic Customer Details")

    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    education = st.selectbox(
        "Education",
        [
            "Graduate School",
            "University",
            "High School",
            "Others"
        ]
    )

    marriage = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Others"]
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    # ==================================
    # 5. REPAYMENT STATUS
    # ==================================

    st.subheader("Repayment Status")

    pay_values = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    pay_0 = st.selectbox(
        "PAY_0 - Most Recent Month",
        pay_values
    )

    pay_2 = st.selectbox(
        "PAY_2 - Previous 2 Months",
        pay_values
    )

    pay_3 = st.selectbox(
        "PAY_3 - Previous 3 Months",
        pay_values
    )

    pay_4 = st.selectbox(
        "PAY_4 - Previous 4 Months",
        pay_values
    )

    pay_5 = st.selectbox(
        "PAY_5 - Previous 5 Months",
        pay_values
    )

    pay_6 = st.selectbox(
        "PAY_6 - Previous 6 Months",
        pay_values
    )

    # ==================================
    # 6. BILL AMOUNTS
    # ==================================

    st.subheader("Bill Amounts")

    bill_amt1 = st.number_input("Bill Amount 1", value=0)
    bill_amt2 = st.number_input("Bill Amount 2", value=0)
    bill_amt3 = st.number_input("Bill Amount 3", value=0)
    bill_amt4 = st.number_input("Bill Amount 4", value=0)
    bill_amt5 = st.number_input("Bill Amount 5", value=0)
    bill_amt6 = st.number_input("Bill Amount 6", value=0)

    # ==================================
    # 7. PREVIOUS PAYMENT AMOUNTS
    # ==================================

    st.subheader("Previous Payment Amounts")

    pay_amt1 = st.number_input("Payment Amount 1", value=0)
    pay_amt2 = st.number_input("Payment Amount 2", value=0)
    pay_amt3 = st.number_input("Payment Amount 3", value=0)
    pay_amt4 = st.number_input("Payment Amount 4", value=0)
    pay_amt5 = st.number_input("Payment Amount 5", value=0)
    pay_amt6 = st.number_input("Payment Amount 6", value=0)

    # ==================================
    # 8. PREDICTION BUTTON
    # ==================================

    predict_button = st.form_submit_button("Predict")

# ==================================
# 9. MAKE PREDICTION
# ==================================

if predict_button:

    customer_data = {
        "LIMIT_BAL": limit_bal,
        "AGE": age,

        "PAY_0": pay_0,
        "PAY_2": pay_2,
        "PAY_3": pay_3,
        "PAY_4": pay_4,
        "PAY_5": pay_5,
        "PAY_6": pay_6,

        "BILL_AMT1": bill_amt1,
        "BILL_AMT2": bill_amt2,
        "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4,
        "BILL_AMT5": bill_amt5,
        "BILL_AMT6": bill_amt6,

        "PAY_AMT1": pay_amt1,
        "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4,
        "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6,

        "SEX_2": 1 if sex == "Female" else 0,

        "EDUCATION_2": 1 if education == "University" else 0,
        "EDUCATION_3": 1 if education == "High School" else 0,
        "EDUCATION_4": 1 if education == "Others" else 0,

        "MARRIAGE_2": 1 if marriage == "Single" else 0,
        "MARRIAGE_3": 1 if marriage == "Others" else 0
    }

    input_df = pd.DataFrame([customer_data])

    # Arrange features in the original training order
    input_df = input_df[feature_names]

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # ==================================
    # 10. DISPLAY PREDICTION RESULT
    # ==================================

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "Customer may default on credit card payment."
        )
    else:
        st.success(
            "Customer may not default on credit card payment."
        )

    st.caption(
        "This prediction is an estimate from a machine-learning "
        "model, not a guarantee of future customer behaviour."
    )
