# Credit Card Default Prediction

A Machine Learning project that predicts whether credit card customers are likely to default on their payments, using Python, Scikit-learn and Streamlit.

## 🚀 Live Application

**Try the application here:**

[Credit Card Default Prediction – Live Demo](https://credit-card-default-prediction-3utbfsxkdekbsc8zx5d94y.streamlit.app/)

## 📌 Project Overview

Credit card default is a major concern for financial institutions because unpaid debts can result in financial losses.

This project uses historical credit card customer data to develop a machine learning model that predicts the likelihood of payment default.

The goal is to demonstrate how data analysis and machine learning can support credit risk assessment and decision-making.

## 🎯 Problem Statement

Financial institutions need reliable ways to identify customers who may fail to meet their credit card payment obligations.

This project explores how machine learning can use customer information, repayment history, bill amounts and previous payment amounts to predict potential defaults.

## 🎯 Project Objectives

- Clean and prepare the credit card dataset.
- Perform Exploratory Data Analysis (EDA).
- Identify patterns and trends in customer repayment behaviour.
- Compare different machine learning algorithms.
- Train and evaluate a predictive model.
- Develop an interactive web application for making predictions.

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

The project uses the UCI Credit Card Default dataset.

- Total records: 30,000
- Target variable: Default payment next month
- Features include credit limit, age, repayment status, bill amounts and previous payment amounts.

## 🤖 Machine Learning Models

The following algorithms were compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting

**Selected Model:** Gradient Boosting Classifier.

## 📈 Model Performance

The selected Gradient Boosting model achieved:

- Accuracy: 81.85%
- ROC-AUC: 0.7802
- Default-class precision: 0.67
- Default-class recall: 0.36
- Default-class F1-score: 0.47

The most influential feature was the most recent repayment status (PAY_0).

## 🔍 Key Findings

- Recent repayment behaviour was an important predictor of credit card default.
- Customers' repayment histories provided useful information for assessing default risk.
- Gradient Boosting achieved the highest accuracy among the models compared in this project.

## ⚠️ Model Limitations

Although the model achieved 81.85% accuracy, its recall for the default class was approximately 36%.

This means the model failed to identify some customers who actually defaulted.

Further improvements could include class-imbalance handling, hyperparameter tuning and additional model evaluation.

The model should be treated as a learning and portfolio project, not as a standalone financial decision-making system.

## 💻 Project Structure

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

## ▶️ How to Run the Project Locally

1. Clone the repository:

```bash
git clone https://github.com/AKINKUNMI286/credit-card-default-prediction.git
```

2. Navigate into the project folder:

```bash
cd credit-card-default-prediction
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 👨‍💻 Author

**Ademola AKINKUNMI**

Aspiring Data Scientist | Data Analyst

GitHub: [AKINKUNMI286](https://github.com/AKINKUNMI286)

---

*This project was developed as part of my practical learning journey in Data Science and Machine Learning.*
