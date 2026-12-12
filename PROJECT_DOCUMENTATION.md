-# CREDIT CARD DEFAULT PREDICTION PROJECT

## 1. Introduction

This project focuses on developing a Machine Learning model that predicts whether a credit card customer is likely to default on their next payment.

The project uses the UCI Credit Card Default dataset, which contains 30,000 customer records and information about customer demographics, credit limits, repayment history, bill amounts, and previous payments.

Python and its data science libraries were used to clean, explore, analyse, and prepare the dataset before building and evaluating different Machine Learning models.

The selected model, Gradient Boosting, was deployed using Streamlit to create an interactive web application where users can enter customer information and receive a default prediction.

The overall goal is to demonstrate how data science and Machine Learning can support credit risk assessment and decision-making.
# CREDIT CARD DEFAULT PREDICTION PROJECT

## 1. Introduction

This project focuses on developing a Machine Learning model that predicts whether a credit card customer is likely to default on their next payment.

The project uses the UCI Credit Card Default dataset, which contains 30,000 customer records and information about customer demographics, credit limits, repayment history, bill amounts, and previous payments.

Python and its data science libraries were used to clean, explore, analyse, and prepare the dataset before building and evaluating different Machine Learning models.

The selected model, Gradient Boosting, was deployed using Streamlit to create an interactive web application where users can enter customer information and receive a default prediction.

The overall goal is to demonstrate how data science and Machine Learning can support credit risk assessment and decision-making.

## 2. Project Objectives

The main objectives of this project are:

1. To understand the factors that contribute to credit card payment defaults.
2. To inspect and clean the credit card dataset.
3. To perform Exploratory Data Analysis (EDA) to identify patterns and relationships.
4. To prepare the dataset for Machine Learning.
5. To build and compare different Machine Learning models.
6. To evaluate model performance using appropriate evaluation metrics.
7. To select a suitable model for predicting customer defaults.
8. To deploy the selected model using Streamlit.
9. To create an interactive application for making customer default predictions.
## 3. Dataset Description

The dataset used for this project is the UCI Credit Card Default dataset.

It contains information about 30,000 credit card customers and 25 columns, including customer identification, demographic information, credit limits, repayment status, bill amounts, and payment amounts.

### Dataset Features

The dataset contains the following categories of information:

1. Customer demographics: Gender, education, marital status, and age.
2. Credit information: Credit limit assigned to each customer.
3. Repayment history: Previous repayment status over six months.
4. Bill statements: Monthly bill amounts.
5. Payment records: Monthly payment amounts.

### Target Variable

The target variable is `default payment next month`.

- 0 = Customer did not default.
- 1 = Customer defaulted.

The dataset was used to train Machine Learning models to identify patterns associated with credit card payment defaults.
## 4. Data Cleaning and Preparation

Before building the Machine Learning models, the dataset was inspected and prepared to ensure data quality.

The following steps were performed:

1. Checked the dataset structure, columns, and data types.
2. Checked for missing values. No missing values were found.
3. Checked for duplicate records. No duplicates were found.
4. Removed the ID column because it does not provide useful predictive information.
5. Grouped certain uncommon categories in the EDUCATION and MARRIAGE columns.
6. Converted categorical variables into numerical features using one-hot encoding.
7. Separated the independent variables (X) from the target variable (y).
8. Divided the dataset into training and testing sets using an 80:20 split.

### Data Splitting

- Training data: 24,000 records.
- Testing data: 6,000 records.
- Random state: 42.
- Stratification was used to maintain the target class distribution in both sets.

These preparation steps made the dataset suitable for Machine Learning model development.
## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset, identify patterns, and discover relationships between variables.

The following analyses were carried out:

1. Univariate analysis to examine individual variables.
2. Bivariate analysis to investigate relationships between two variables.
3. Multivariate analysis to understand relationships among multiple variables.
4. Distribution analysis to examine how customer data is spread.
5. Correlation analysis to identify relationships between numerical features.
6. Data visualization using charts and graphs to communicate findings.

### Key Findings

- The dataset contains 30,000 customer records.
- Approximately 77.88% of customers did not default.
- Approximately 22.12% of customers defaulted.
- The target variable is imbalanced because the non-default class contains more records.
- Repayment status, particularly PAY_0, was an important factor in predicting default.

EDA helped reveal important patterns and guided the subsequent Machine Learning process.
## 6. Machine Learning Model Development

After data cleaning, exploration, and preparation, different Machine Learning algorithms were trained to predict credit card payment defaults.

The dataset was divided into:
- Training set: 24,000 records (80%).
- Testing set: 6,000 records (20%).

The following Machine Learning algorithms were developed and compared:

1. Dummy Classifier
2. Logistic Regression
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)
6. Gradient Boosting Classifier

### Model Selection

Gradient Boosting was selected as the leading model based on its overall evaluation performance.

It achieved:
- Accuracy: 81.85%.
- F1-score: 46.70%.
- ROC-AUC: 0.7802.
- Average Precision: 0.5573.
The selected model was then prepared for saving and deployment.
## 7. Model Evaluation

After training the different Machine Learning models, their performance was evaluated using several evaluation metrics.

The selected Gradient Boosting model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 81.85% |
| F1-score | 46.70% |
| ROC-AUC | 0.7802 |
| Average Precision | 0.5573 |

### Confusion Matrix

The model produced the following confusion matrix:

```text
[[4529, 144],
 [1003, 324]]
```

This indicates that:
- 4,529 customers were correctly predicted as non-defaulters.
- 144 non-defaulters were incorrectly predicted as defaulters.
- 1,003 defaulters were incorrectly predicted as non-defaulters.
- 324 defaulters were correctly predicted as defaulters.

The results show that the model performs reasonably well overall but has difficulty identifying some customers who will default.

## 8. Model Saving and Deployment Preparation

After selecting Gradient Boosting, the trained model was saved using Joblib.

The following files were created:

1. `gradient_boosting_model.pkl` – contains the trained Machine Learning model.
2. `model_features.pkl` – contains the feature names required by the model.

The saved model was successfully loaded and tested to confirm that it could generate predictions.

## 9. Model Deployment Using Streamlit

The trained Gradient Boosting model was deployed using Streamlit to create an interactive web application.

The application allows users to enter customer information, including:

- Credit limit.
- Gender.
- Education.
- Marital status.
- Age.
- Repayment history.
- Monthly bill amounts.
- Monthly payment amounts.

After entering the information, users can click the prediction button to obtain:

1. A predicted customer default outcome.
2. An estimated probability of default.

The application was successfully launched and tested locally.

## 10. Key Findings

The following findings were obtained from the project:

1. Approximately 77.88% of customers did not default, while 22.12% defaulted.
2. The target variable was imbalanced.
3. Repayment history was important in predicting customer default.
4. PAY_0 was the most influential feature in the selected model, contributing approximately 63.42% of the model's feature importance.
5. PAY_2 was another important feature, contributing approximately 7.55%.
6. Gradient Boosting achieved an accuracy of 81.85%.
7. The model was successfully deployed through a Streamlit application.

## 11. Limitations and Recommendations

### Project Limitations

1. The dataset contains historical information, which may not fully represent future customer behaviour.
2. The target classes are imbalanced, with fewer defaulters than non-defaulters.
3. The selected model has a relatively low recall for the default class, identifying approximately 24.4% of actual defaulters.
4. The model may not perform equally well on customers from different populations or financial institutions.
5. The application is currently a local demonstration and is not publicly hosted.

### Recommendations

1. Explore techniques for handling imbalanced datasets.
2. Investigate methods to improve the model's ability to identify defaulters.
3. Evaluate additional Machine Learning algorithms.
4. Test the model with new and more recent customer data.
5. Consider deploying the application online.
6. Use model predictions alongside human judgement and other credit risk assessment methods rather than as the sole basis for lending decisions.

## 12. Conclusion

This project successfully demonstrated the application of Data Science and Machine Learning to credit card default prediction.

Using the UCI Credit Card Default dataset, the project covered data loading, inspection, cleaning, exploratory data analysis, feature engineering, model development, model evaluation, and deployment.

Six Machine Learning algorithms were developed and compared. Gradient Boosting was selected as the leading model, achieving an accuracy of 81.85%.

The model was saved and successfully integrated into a Streamlit web application that generates customer default predictions and estimated probabilities.

Although the model has limitations, particularly in identifying actual defaulters, the project demonstrates how historical customer data can be analysed to identify repayment patterns and support credit risk assessment.

Overall, this project provided practical experience in Python programming, data analysis, data visualization, Machine Learning, model evaluation, and application deployment.

## 13. Tools and Technologies Used

The following tools and technologies were used:

- Python – Programming language.
- Pandas – Data manipulation and analysis.
- NumPy – Numerical computations.
- Matplotlib – Data visualization.
- Seaborn – Statistical data visualization.
- Scikit-learn – Machine Learning model development and evaluation.
- Joblib – Saving and loading trained models.
- Jupyter Notebook – Data analysis and experimentation.
- VS Code – Development environment.
- Streamlit – Building and deploying the interactive application.

## 14. Project Status

The Credit Card Default Prediction project has successfully completed its initial development and local deployment.

The next steps include:
- Publishing the project on GitHub.
- Preparing a professional project presentation.
- Exploring improvements to model performance.
- Considering public deployment of the Streamlit application.