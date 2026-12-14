# =====================================
# 0. IMPORT PACKAGES
# =====================================

import joblib
import pandas as pd

# =====================================
# 1. LOAD THE TRAINED MODEL AND THRESHOLD
# =====================================

model = joblib.load("../models/random_forest_pipeline.joblib")          # qualified model: RandomForest

selected_threshold = joblib.load("../models/fraud_threshold.joblib")    # qualified threshold: 0.10



# =====================================
# 2. ENTER NEW TRANSACTION DATA (ALL NEW DATA MUST HAVE SIMILAR PREDICTIVE VARIABLES)
# =====================================

new_transaction = pd.DataFrame([{
    'type': 'TRANSFER',
    'log_amount': 11.92,           # np.log(1 + amount). To get the natural log of amount
    'oldbalanceDest': 50000,
    'oldbalanceOrg': 150000,
    'amount_exceed_oldbalance': 0}])


# =====================================
# 3. PREDICT FRAUD PROBABILITY
# =====================================

fraud_probability = model.predict_proba(
    new_transaction
)[:, 1]


# =====================================
# 4. CLASSIFY THE TRANSACTION
# =====================================

prediction = (
    fraud_probability >= selected_threshold
).astype(int)


# =====================================
# 5. DISPLAY RESULTS
# =====================================

print("FRAUD DETECTION RESULTS")
print("-----------------------")

print(
    f"Fraud Probability: {fraud_probability[0] * 100:.2f}%"
)


if prediction[0] == 1:
    print("Prediction: POTENTIAL FRAUD")
else:
    print("Prediction: LEGITIMATE TRANSACTION")