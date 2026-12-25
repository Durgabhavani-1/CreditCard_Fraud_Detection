# Credit Card Fraud Detection

## Project Statement
The goal of this project is to detect fraudulent credit card transactions using machine learning models.
It implements three models — Logistic Regression, Support Vector Machine (SVM), and Random Forest — to classify transactions as fraudulent or normal.
The project also allows manual testing of transactions in real-time.

## Prerequisites
- Python 3.10 or higher
- Libraries:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - joblib

You can install all libraries using the `requirements.txt` file provided.

## Installation

1. Clone the repository:

git clone https://github.com/YourUsername/CreditCard_Fraud_Detection.git

2. Navigate to the project folder:

cd CreditCard_Fraud_Detection

3. Install dependencies:

pip install -r requirements.txt

## Working

1. Load Dataset  
   The project uses `creditcard_2023.csv`, which contains anonymized transaction features (V1 to V28), Amount, and the target Class.

2. Data Preprocessing  
   - Drop missing values  
   - Scale features using StandardScaler  
   - Split data into train and test sets  

3. Train Models  
   - Logistic Regression  
   - Support Vector Machine (SVM)  
   - Random Forest  

4. Model Evaluation  
   - Accuracy, Precision, Recall, F1 Score  
   - Confusion Matrix & Classification Report  
   - ROC Curve  

5. Select Best Model  
   The model with the highest accuracy is saved as `best_model.pkl` using joblib.

6. Manual Transaction Testing  
   - Enter transaction values (V1–V28 and Amount)  
   - Predict whether it is fraudulent  
   - Show probability of fraud

## Assumptions
- All feature values (V1–V28 and Amount) are numeric.  
- Dataset is clean, no missing target values.  
- Fraud is labeled as 1, normal transactions as 0.  
- id column is ignored for modeling.

## Standard Commands to Run

1. Run the project:

python fraud_detection.py

2. Enter manual transaction details when prompted.

3. To use the saved model (`best_model.pkl`) to skip training:

import joblib
best_model = joblib.load("best_model.pkl")

4. Predict a new transaction:

manual_scaled = scaler.transform([manual_transaction])
prediction = best_model.predict(manual_scaled)
probability = best_model.predict_proba(manual_scaled)[0][1]

## Example Input

V1: -1.359807  
V2: -0.072781  
V3: 2.536347  
...  
V28: -0.021053  
Amount: 149.62

