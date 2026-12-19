 # Payment Transaction Fraud Detection: Statistical Analysis and Machine Learning

*Last updated: December 2026*

---

## Summary

This project analyses 6,362,620 payment transactions from the PaySim synthetic financial dataset to identify patterns associated with fraudulent activity and develop a machine learning model for fraud detection.

Fraudulent transactions account for approximately **0.13%** of the dataset, making this a highly imbalanced classification problem. The project combines exploratory data analysis, ordinary least squares (OLS) regression, two-way ANOVA and classification modelling.

Logistic Regression and Random Forest classifiers were evaluated. The final Random Forest model, using a probability threshold of **0.10**, achieved the following results on the held-out test set:

- **Precision: 44.32%**
- **Recall: 91.66%**
- **Accuracy: 99.84%**
- **False Positive Rate: 0.15%**

The final model met the project's three performance requirements: precision of at least 10%, recall of at least 90%, and a false-positive rate below 1%.

---

## Context

Financial institutions and payment service providers process large volumes of transactions, making manual fraud detection difficult to scale.

Automated fraud detection can help identify suspicious transaction patterns and prioritise transactions for investigation. However, fraud detection is challenging because legitimate transactions greatly outnumber fraudulent ones. A model can achieve high accuracy while still missing fraud or generating too many unnecessary alerts.

This project investigates transaction patterns and develops a classifier with an emphasis on identifying fraudulent transactions while limiting false alerts on legitimate transactions.

---

## Project Objectives

1. Explore transaction data to identify patterns associated with fraudulent activity.
2. Investigate whether transaction amounts differ across transaction types and fraud status.
3. Apply statistical analysis to examine relationships between transaction characteristics and fraud.
4. Develop classification models to predict potentially fraudulent transactions.
5. Evaluate model performance against predefined precision, recall and false-positive requirements.

### Model Performance Requirements

| Metric | Project requirement |
|---|---:|
| Precision | ≥ 10% |
| Recall | ≥ 90% |
| False Positive Rate | < 1% |

---

## Data

**Dataset:** PaySim — Synthetic Financial Datasets for Fraud Detection

**Original file:** `PS_20174392719_1491204439457_log.csv`

The dataset contains:

- **6,362,620 transactions**
- **10 columns** after removing `isFlaggedFraud`
- Transaction types including `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN` and `DEBIT`
- A target variable named `isFraud`

The target variable is defined as:

- `0` = Legitimate transaction
- `1` = Fraudulent transaction

The observed class distribution is:

| Transaction class | Share |
|---|---:|
| Legitimate | 99.8709% |
| Fraudulent | 0.1291% |

The `isFlaggedFraud` column was removed during the initial data preparation and was not used as a predictive feature.

---

## Methodology

### 1. Exploratory Data Analysis

The initial exploration used pandas, NumPy, Matplotlib and Seaborn to examine:

- Dataset structure, dimensions and data types.
- Missing values and duplicate records.
- Fraud and legitimate transaction proportions.
- Transaction amount distributions and skewness.
- Average transaction amounts by fraud status.
- Fraud distribution across transaction types.

The analysis found that the original transaction amount variable was strongly right-skewed. The average transaction amount for fraudulent transactions was substantially higher than that of legitimate transactions.

![transaction_skewness](visualisation/transaction_skewness.PNG)

### 2. Regression and Statistical Analysis

An OLS regression model was first fitted to investigate whether transaction amount differed by transaction type and fraud status.

The initial model used:

- Dependent variable: `amount`
- Independent variables: `type` and `isFraud`
- Interaction: `type × isFraud`

The initial model showed a rank-deficiency issue because some transaction types contained no fraudulent observations. The analysis was therefore restricted to `CASH_OUT` and `TRANSFER`, the two transaction types in the dataset that contained fraudulent transactions.

The transaction amount was then transformed using `np.log1p()` to reduce skewness.

The log-transformed OLS model was used for a two-way ANOVA to examine:

- The effect of transaction type on log-transformed transaction amount.
- The effect of fraud status on log-transformed transaction amount.
- The interaction between transaction type and fraud status.


For this statistical analysis, transaction types were restricted to CASH_OUT and TRANSFER because these were the transaction types containing fraudulent observations in the dataset.

### 3. Feature Engineering

Two features were created for predictive modelling:

- `log_amount`: Natural logarithm of the transaction amount, calculated using `np.log1p(amount)`.
- `amount_exceed_oldbalance`: Binary indicator equal to 1 when the transaction amount exceeds the sender's previous balance, and 0 otherwise.

The final Random Forest model used these predictive variables:

- `type`
- `log_amount`
- `oldbalanceDest`
- `oldbalanceOrg`
- `amount_exceed_oldbalance`

The sender and recipient identifiers were not included because they are identifiers rather than generalisable transaction characteristics. Post-transaction balance variables were also excluded to avoid using information that would not be available before the transaction is completed.

### 4. Predictive Modelling

Two classification algorithms were evaluated.

**Logistic Regression**

The notebook tested Logistic Regression using:

- `class_weight='balanced'` to account for the rare fraud class.
- `StandardScaler` for numerical features.
- `OneHotEncoder` for the categorical transaction type.
- An initial feature set using the original transaction amount and `step`.
- A second feature set using `log_amount` and excluding `step`.

The Logistic Regression models achieved high recall but did not meet the precision and false-positive requirements.

**Random Forest Classifier**

The final model used a Random Forest pipeline with:

- 200 trees (`n_estimators=200`).
- `class_weight='balanced'`.
- `random_state=42`.
- `n_jobs=-1`.
- `StandardScaler` for numerical features.
- `OneHotEncoder(handle_unknown='ignore')` for transaction type.

The data was split into:

- 60% training data.
- 20% validation data.
- 20% test data.

To reduce computational requirements, the model was trained on a stratified sample of 500,000 observations from the training portion. The validation and test sets were kept separate from this training sample.

### 5. Probability Threshold Selection

The default classification threshold of 0.50 did not provide the required recall.

The Random Forest threshold was adjusted to **0.10**. A transaction with a predicted fraud probability of 10% or higher is classified as `POTENTIAL FRAUD`.

The threshold was assessed on the validation set before the final evaluation on the held-out test set.

---

## Results

### Exploratory and Statistical Findings

The average transaction amounts in the full dataset were:

| Transaction class | Average transaction amount |
|---|---:|
| Legitimate | 178,197 |
| Fraudulent | 1,467,967 |

The average fraudulent transaction amount was substantially higher than the average legitimate transaction amount in this dataset.

After filtering to `CASH_OUT` and `TRANSFER`, the analysis retained **2,770,409 transactions** and removed **3,592,211 transactions** from the statistical analysis.

The descriptive group means were:

| Transaction type | Fraudulent mean amount | Legitimate mean amount |
|---|---:|---:|
| CASH_OUT | 1,455,103 | 173,917 |
| TRANSFER | 1,480,892 | 906,229 |

The log transformation reduced the amount variable's skewness in the filtered dataset from approximately **21.93** to **-0.70**.

The OLS model's R-squared increased from approximately **0.153** for the raw amount model to **0.172** for the log-transformed model. Residual skewness decreased from approximately **35.67** to **-1.31**.

The two-way ANOVA reported statistically significant effects for transaction type, fraud status and their interaction (p < 0.001). This indicates that the relationship between transaction amount and fraud status differed across the two transaction types examined.

### Logistic Regression

The Logistic Regression models achieved high recall but did not satisfy the project's precision and false-positive requirements.

For the second Logistic Regression version, the notebook reported:

Logistic RegerssionConfusion Matrix

![logistic_regression_matrix](visualisation/logistic_regression.PNG)

- Precision: 1.52%
- Recall: 92.27%
- False Positive Rate: 4.30%

The model identified a high proportion of fraudulent transactions, but the false-positive rate remained above the project's maximum acceptable level.

### Random Forest

At the default threshold of 0.50, the validation results were:

- Precision: 82.03%
- Recall: 75.84%
- False Positive Rate: 0.02%

The model had strong precision and a low false-positive rate, but recall was below the required 90%.

Reducing the threshold to 0.10 improved recall. The validation results became:

Random Forest Confusion Matrix (threshold 0.10)

![random forest (probalility threshold 0.10)](visualisation/rdf_t1.PNG)

- Precision: 43.63%
- Recall: 91.11%
- Accuracy: 99.84%
- False Positive Rate: 0.15%

### Final Random Forest Test Results

The selected threshold was then evaluated on the held-out test set.

| Metric | Required | Test result | Outcome |
|---|---:|---:|---|
| Precision | ≥ 10% | 44.32% | Met |
| Recall | ≥ 90% | 91.66% | Met |
| False Positive Rate | < 1% | 0.15% | Met |
| Accuracy | — | 99.84% | Reported |

**What the results mean**

- **Precision (44.32%):** Of the transactions flagged as potential fraud, approximately 44% were actually fraudulent.
- **Recall (91.66%):** The model identified approximately 92% of the fraudulent transactions in the test set.
- **False Positive Rate (0.15%):** Approximately 0.15% of legitimate transactions were incorrectly flagged as potential fraud.


---

## Interpretation

- The severe class imbalance makes accuracy alone an insufficient measure of fraud detection performance.
- Logistic Regression achieved high recall but did not meet the precision and false-positive requirements.
- Random Forest provided a stronger balance between identifying fraudulent transactions and limiting unnecessary alerts.
- Reducing the Random Forest threshold to 0.10 increased recall above the required 90%, while the false-positive rate remained below 1%.
- A precision of 44.32% also means that more than half of the transactions flagged by the model were legitimate. The model's alerts should therefore support investigation rather than be treated as confirmed fraud.

From a business perspective, the model could help a fraud investigation team prioritise suspicious transactions while limiting the proportion of legitimate transactions incorrectly flagged.

---

## Conclusion

The project combines exploratory data analysis, statistical analysis and machine learning to investigate payment fraud patterns and build a fraud classification model.

The Random Forest classifier with a probability threshold of **0.10** was selected as the final model because it met all three predefined performance requirements on the held-out test set:

- Precision: **44.32%**
- Recall: **91.66%**
- False Positive Rate: **0.15%**

The trained Random Forest pipeline and selected threshold were saved as Joblib artifacts. A separate Python script loads these artifacts, accepts new transaction features, calculates a fraud probability and classifies the transaction as either `POTENTIAL FRAUD` or `LEGITIMATE TRANSACTION`.

This is a portfolio project using synthetic data. The model would require further validation, monitoring and testing on real-world transaction data before any production use.

---

## Next Steps

- Test the model on additional and more recent transaction datasets.
- Monitor model performance for drift as transaction patterns change.
- Investigate additional features that may improve fraud detection.
- Evaluate model performance across transaction types.
- Examine probability calibration and threshold stability.
- Develop an API or dashboard to make transaction risk predictions accessible.

---

## Limitations

- PaySim is a synthetic dataset and may not represent all real-world payment behaviours.
- Fraudulent transactions account for approximately 0.13% of the original dataset.
- The Random Forest was trained on a 500,000-observation sample of the training data rather than the full training portion.
- The statistical analysis was restricted to `CASH_OUT` and `TRANSFER` because the other transaction types had no fraudulent observations in this dataset.
- Statistical associations do not establish causation.
- The selected probability threshold is specific to this model and dataset.
- The model has not been tested in a live financial transaction environment.

---

## Tools and Technologies

- **Programming:** Python
- **Data Analysis:** pandas, NumPy
- **Statistical Analysis:** statsmodels, SciPy
- **Machine Learning:** scikit-learn
- **Visualisation:** Matplotlib, Seaborn
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

---

## Repository Structure

```text
payment-transaction-fraud-detection/
│
├── Data/
│   └── PS_20174392719_1491204439457_log.csv
│
├── notebooks/
│   └── fraud_detection_and_prediction.ipynb
│
├── models/
│   ├── random_forest_pipeline.joblib
│   └── fraud_threshold.joblib
│
├── src/
│   └── fraud_detection_model.py
│
├── requirements.txt
└── README.md
