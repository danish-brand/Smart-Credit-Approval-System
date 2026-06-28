# ==========================================
# Smart Credit Approval System
# File : predict.py
# ==========================================

import joblib
import numpy as np


# ==========================================
# Load Models
# ==========================================

logistic = joblib.load("models/logistic_regression.pkl")
knn = joblib.load("models/knn.pkl")
decision_tree = joblib.load("models/decision_tree.pkl")
random_forest = joblib.load("models/random_forest.pkl")
svm = joblib.load("models/svm.pkl")

# ==========================================
# Load Scaler
# ==========================================

scaler = joblib.load("models/scaler.pkl")


# ==========================================
# User Input
# ==========================================
nam=str("enter the name")
age = int(input("Enter Age : "))
income = float(input("Enter Income : "))
credit_score = int(input("Enter Credit Score : "))
loan_amount = float(input("Enter Loan Amount : "))

print("\nEmployment")
print("1 = Yes")
print("0 = No")
employment = int(input("Enter Choice : "))

print("\nMarried")
print("1 = Yes")
print("0 = No")
married = int(input("Enter Choice : "))


# ==========================================
# Create Input Array
# ==========================================

customer = np.array([
    [   nam,
        age,
        income,
        credit_score,
        loan_amount,
        employment,
        married
    ]
])


# ==========================================
# Feature Scaling
# ==========================================

customer = scaler.transform(customer)


# ==========================================
# Models Dictionary
# ==========================================

models = {

    "Logistic Regression": logistic,
    "KNN": knn,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "SVM": svm

}


print("\n====================================")
print(" CREDIT APPROVAL PREDICTION ")
print("====================================\n")


# ==========================================
# Prediction
# ==========================================

for name, model in models.items():

    prediction = model.predict(customer)[0]

    if prediction == 1:
        print(f"{name:22} : Approved")
    else:
        print(f"{name:22} : Rejected")