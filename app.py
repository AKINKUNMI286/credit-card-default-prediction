
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# 2. LOAD MODEL AND FEATURES
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "gradient_boosting_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "model_features.pkl")

try:
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)

except Exception as e:
    st.error("Unable to load the prediction model.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("💳 Credit Card Default Prediction")

st.write(
    "Predict whether a credit card customer may default "
    "on their payment using Machine Learning."
)

st.divider()


# ==========================================
# 4. HELPER FUNCTION FOR DATA PREPARATION
# ==========================================

def prepare_customer_data(data):

    customer_data = {
        "LIMIT_BAL": data["LIMIT_BAL"],
        "AGE": data["AGE"],

        "PAY_0": data["PAY_0"],
        "PAY_2": data["PAY_2"],
        "PAY_3": data["PAY_3"],
        "PAY_4": data["PAY_4"],
        "PAY_5": data["PAY_5"],
        "PAY_6": data["PAY_6"],

        "BILL_AMT1": data["BILL_AMT1"],
        "BILL_AMT2": data["BILL_AMT2"],
        "BILL_AMT3": data["BILL_AMT3"],
        "BILL_AMT4": data["BILL_AMT4"],
        "BILL_AMT5": data["BILL_AMT5"],
        "BILL_AMT6": data["BILL_AMT6"],

        "PAY_AMT1": data["PAY_AMT1"],
        "PAY_AMT2": data["PAY_AMT2"],
        "PAY_AMT3": data["PAY_AMT3"],
        "PAY_AMT4": data["PAY_AMT4"],
        "PAY_AMT5": data["PAY_AMT5"],
        "PAY_AMT6": data["PAY_AMT6"],

        "SEX_2": 1 if data["SEX"] == 2 else 0,

        "EDUCATION_2": 1 if data["EDUCATION"] == 2 else 0,
        "EDUCATION_3": 1 if data["EDUCATION"] == 3 else 0,
        "EDUCATION_4": 1 if data["EDUCATION"] == 4 else 0,

        "MARRIAGE_2": 1 if data["MARRIAGE"] == 2 else 0,
        "MARRIAGE_3": 1 if data["MARRIAGE"] == 3 else 0
    }

    return customer_data


def make_model_input(dataframe):

    records = [
        prepare_customer_data(row)
        for _, row in dataframe.iterrows()
    ]

    input_df = pd.DataFrame(records)

    return input_df.reindex(
        columns=feature_names,
        fill_value=0
    )


# ==========================================
# 5. CREATE TWO APPLICATION SECTIONS
# ==========================================

individual_tab, bulk_tab = st.tabs(
    ["👤 Individual Prediction", "📁 Bulk Prediction"]
)


# ==========================================
# 6. INDIVIDUAL CUSTOMER PREDICTION
# ==========================================

with individual_tab:

    st.header("Individual Customer Prediction")

    st.write(
        "Enter the customer's information below "
        "to generate a prediction."
    )

    with st.form(key="individual_customer_form"):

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

        st.subheader("Bill Amounts")

        bill_amt1 = st.number_input("Bill Amount 1", value=0)
        bill_amt2 = st.number_input("Bill Amount 2", value=0)
        bill_amt3 = st.number_input("Bill Amount 3", value=0)
        bill_amt4 = st.number_input("Bill Amount 4", value=0)
        bill_amt5 = st.number_input("Bill Amount 5", value=0)
        bill_amt6 = st.number_input("Bill Amount 6", value=0)

        st.subheader("Previous Payment Amounts")

        pay_amt1 = st.number_input("Payment Amount 1", value=0)
        pay_amt2 = st.number_input("Payment Amount 2", value=0)
        pay_amt3 = st.number_input("Payment Amount 3", value=0)
        pay_amt4 = st.number_input("Payment Amount 4", value=0)
        pay_amt5 = st.number_input("Payment Amount 5", value=0)
        pay_amt6 = st.number_input("Payment Amount 6", value=0)

        predict_button = st.form_submit_button(
            "Predict Default"
        )

    if predict_button:

        individual_data = {
            "LIMIT_BAL": limit_bal,
            "SEX": 2 if sex == "Female" else 1,

            "EDUCATION": {
                "Graduate School": 1,
                "University": 2,
                "High School": 3,
                "Others": 4
            }[education],

            "MARRIAGE": {
                "Married": 1,
                "Single": 2,
                "Others": 3
            }[marriage],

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
            "PAY_AMT6": pay_amt6
        }

        try:
            customer_df = pd.DataFrame([individual_data])
            input_df = make_model_input(customer_df)

            prediction = model.predict(input_df)[0]

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "⚠️ Default Expected: This customer "
                    "is predicted to default on payment."
                )
            else:
                st.success(
                    "✅ No Default Expected: This customer "
                    "is predicted not to default on payment."
                )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_df)[0]
                classes = list(model.classes_)

                if 1 in classes:
                    probability = probabilities[classes.index(1)]

                    st.metric(
                        "Estimated Default Probability",
                        f"{probability * 100:.2f}%"
                    )

        except Exception as e:
            st.error("An error occurred during prediction.")
            st.exception(e)


# ==========================================
# 7. BULK CUSTOMER PREDICTION
# ==========================================

with bulk_tab:

    st.header("Bulk Customer Prediction")

    st.write(
        "Upload a CSV file containing multiple customer records. "
        "The application will predict all customers together."
    )

    st.info(
        "Use the sample template below to prepare your customer data. "
        "The CSV must contain the required columns and numeric values."
    )

    # ======================================
    # SAMPLE CSV TEMPLATE
    # ======================================

    required_columns = [
        "LIMIT_BAL",
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6"
    ]

    sample_customer = {
        "LIMIT_BAL": 50000,
        "SEX": 1,
        "EDUCATION": 1,
        "MARRIAGE": 1,
        "AGE": 30,
        "PAY_0": -2,
        "PAY_2": -2,
        "PAY_3": -2,
        "PAY_4": -2,
        "PAY_5": -2,
        "PAY_6": -2,
        "BILL_AMT1": 0,
        "BILL_AMT2": 0,
        "BILL_AMT3": 0,
        "BILL_AMT4": 0,
        "BILL_AMT5": 0,
        "BILL_AMT6": 0,
        "PAY_AMT1": 0,
        "PAY_AMT2": 0,
        "PAY_AMT3": 0,
        "PAY_AMT4": 0,
        "PAY_AMT5": 0,
        "PAY_AMT6": 0
    }

    sample_df = pd.DataFrame([sample_customer])

    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="credit_card_customer_template.csv",
        mime="text/csv",
        key="download_sample_template"
    )

    st.caption(
        "SEX: 1 = Male, 2 = Female. "
        "EDUCATION: 1 = Graduate School, 2 = University, "
        "3 = High School, 4 = Others. "
        "MARRIAGE: 1 = Married, 2 = Single, 3 = Others."
    )

    st.caption(
        "The sample contains illustrative values only. "
        "Use the same column names for every customer."
    )

    st.divider()

    # ======================================
    # UPLOAD CUSTOMER CSV
    # ======================================

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"],
        key="bulk_customer_upload"
    )

    if uploaded_file is not None:

        try:
            bulk_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Customer Data")

            st.dataframe(
                bulk_data.head(10),
                use_container_width=True
            )

            missing_columns = [
                column
                for column in required_columns
                if column not in bulk_data.columns
            ]

            if missing_columns:

                st.error(
                    "Your CSV is missing these required columns: "
                    + ", ".join(missing_columns)
                )

            elif bulk_data.empty:

                st.error("Your uploaded CSV contains no customer records.")

            else:

                if "ID" in bulk_data.columns:
                    customer_ids = bulk_data["ID"].reset_index(drop=True)
                else:
                    customer_ids = pd.Series(
                        range(1, len(bulk_data) + 1),
                        name="Customer"
                    )

                numeric_data = bulk_data[required_columns].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if numeric_data.isna().any().any():

                    st.error(
                        "Some required fields contain missing or "
                        "non-numeric values. Please correct your CSV."
                    )

                elif (
                    not numeric_data["SEX"].isin([1, 2]).all()
                    or not numeric_data["EDUCATION"].isin([1, 2, 3, 4]).all()
                    or not numeric_data["MARRIAGE"].isin([1, 2, 3]).all()
                ):

                    st.error(
                        "Invalid category values found. Check the "
                        "SEX, EDUCATION and MARRIAGE codes in your CSV."
                    )

                elif (
                    (numeric_data["AGE"] < 18).any()
                    or (numeric_data["AGE"] > 100).any()
                    or (numeric_data["LIMIT_BAL"] < 0).any()
                ):

                    st.error(
                        "Please check the AGE and LIMIT_BAL values."
                    )

                else:

                    st.success(
                        f"{len(bulk_data):,} customer records uploaded successfully."
                    )

                    run_bulk_prediction = st.button(
                        "🚀 Predict All Customers",
                        key="run_bulk_prediction"
                    )

                    if run_bulk_prediction:

                        try:
                            model_input = make_model_input(numeric_data)

                            predictions = model.predict(model_input)

                            results = pd.DataFrame({
                                "Customer_ID": customer_ids,
                                "Prediction": [
                                    "Default Expected" if p == 1
                                    else "No Default Expected"
                                    for p in predictions
                                ]
                            })

                            if hasattr(model, "predict_proba"):

                                probabilities = model.predict_proba(
                                    model_input
                                )

                                classes = list(model.classes_)

                                if 1 in classes:
                                    default_probabilities = probabilities[
                                        :, classes.index(1)
                                    ]

                                    results["Default_Probability"] = (
                                        default_probabilities * 100
                                    ).round(2)

                            st.divider()

                            st.subheader("Bulk Prediction Results")

                            total_customers = len(results)

                            default_count = sum(predictions == 1)

                            no_default_count = sum(predictions == 0)

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Total Customers",
                                f"{total_customers:,}"
                            )

                            col2.metric(
                                "Default Expected",
                                f"{default_count:,}"
                            )

                            col3.metric(
                                "No Default Expected",
                                f"{no_default_count:,}"
                            )

                            st.dataframe(
                                results,
                                use_container_width=True
                            )

                            csv_results = results.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                label="⬇️ Download Prediction Results",
                                data=csv_results,
                                file_name="credit_card_prediction_results.csv",
                                mime="text/csv",
                                key="download_bulk_results"
                            )

                            st.success(
                                "Bulk predictions completed successfully!"
                            )

                        except Exception as e:

                            st.error(
                                "An error occurred during bulk prediction."
                            )

                            st.exception(e)

        except Exception as e:

            st.error(
                "Unable to read this CSV file. Please check its format."
            )

            st.exception(e)


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Credit Card Default Prediction | "
    "Machine Learning Portfolio Project"
)
