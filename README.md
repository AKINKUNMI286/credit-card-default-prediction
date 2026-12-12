# 💳 Credit Card Default Prediction System

An end-to-end Machine Learning project that predicts whether a credit card customer is likely to default on their next payment. The application supports both individual customer predictions and bulk predictions through CSV file uploads.

## 🚀 Live Application

[Open the Credit Card Default Prediction App](https://credit-card-default-prediction-3utbfsxkdekbsc8zx5d94y.streamlit.app/)

## 📌 Project Overview

Credit card default is a major challenge for financial institutions. Identifying customers who may fail to make their payments can help banks improve credit risk assessment and make better lending decisions.

This project uses machine learning to predict the likelihood of credit card payment default based on customer information, repayment history, bill amounts, and previous payment amounts.

## 🎯 Project Objectives

- Analyse credit card customer data.
- Identify patterns associated with payment default.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Train and compare multiple machine learning models.
- Develop a predictive system for credit risk assessment.
- Deploy the model using Streamlit.
- Support individual and bulk customer predictions.

## 🛠️ Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib
- GitHub

## 📊 Dataset

The project uses the UCI Credit Card Default dataset, containing 30,000 customer records.

The dataset includes:
- Credit limit
- Customer demographic information
- Repayment status
- Bill statement amounts
- Previous payment amounts
- Default payment status

## ⚙️ Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting Classifier

### Selected Model

Gradient Boosting Classifier

**Model Accuracy: 81.85%**

Other evaluation metrics:
- ROC-AUC: 0.7802
- Default-class precision: 0.67
- Default-class recall: 0.36
- Default-class F1-score: 0.47

Accuracy alone does not tell the full story. The model's recall shows that it misses some customers who actually default, so its predictions should support—not replace—credit risk assessment.

## 🔍 Key Findings

- Recent repayment status was the most influential feature in predicting default.
- Repayment history provides useful information about customer credit behaviour.
- Gradient Boosting achieved the best accuracy among the models compared.
- Further improvements are needed to identify more actual defaulters.

## 💻 Application Features

The deployed Streamlit application provides two prediction options:

### 1. Individual Customer Prediction
- Enter one customer's information.
- Submit the details for prediction.
- View the predicted outcome and default probability.

### 2. Bulk Customer Prediction
- Download a sample CSV template.
- Prepare customer records using the required columns.
- Upload a CSV containing multiple customers.
- Generate predictions for all uploaded records.
- View a summary of predicted defaults and non-defaults.
- Download the prediction results as a CSV file.

**Important:** Do not upload real or identifiable customer financial information to this public demonstration application. Use synthetic or anonymised data for testing.

## 📁 Project Structure

```text
credit-card-default-prediction/
│
├── app.py
├── default of credit card.ipynb
├── default_credit_card_cleaned.csv
├── gradient_boosting_model.pkl
├── model_features.pkl
├── PROJECT_DOCUMENTATION.md
├── requirements.txt
├── README.md
└── .gitignore
```

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/AKINKUNMI286/credit-card-default-prediction.git
```

Move into the project directory:

```bash
cd credit-card-default-prediction
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## ⚠️ Limitations

- The model does not identify every customer who will default.
- The default-class recall is relatively low.
- Predictions are estimates based on historical data.
- The model should not be used as the sole basis for real financial decisions.

## 👨‍💻 Author

**Ademola AKINKUNMI**

Aspiring Data Analyst | Data Science Enthusiast

GitHub: [AKINKUNMI286](https://github.com/AKINKUNMI286)

---

*This project was developed as part of my practical learning journey in Data Science and Machine Learning.*
