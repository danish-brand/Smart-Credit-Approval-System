import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib

# =========================
# Load Models
# =========================

logistic = joblib.load("models/logistic_regression.pkl")
knn = joblib.load("models/knn.pkl")
decision_tree = joblib.load("models/decision_tree.pkl")
random_forest = joblib.load("models/random_forest.pkl")
svm = joblib.load("models/svm.pkl")

scaler = joblib.load("models/scaler.pkl")

models = {
    "Logistic Regression": logistic,
    "KNN": knn,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "SVM": svm
}

# =========================
# UI Window
# =========================

root = tk.Tk()
root.title("Smart Credit Approval System")
root.geometry("850x650")
root.configure(bg="#1e272e")

# =========================
# Title
# =========================

title = tk.Label(
    root,
    text="SMART CREDIT APPROVAL SYSTEM",
    font=("Arial", 22, "bold"),
    bg="#1e272e",
    fg="#00d2d3"
)
title.pack(pady=15)

# =========================
# Input Frame
# =========================

frame = tk.Frame(root, bg="#2f3640", padx=20, pady=20)
frame.pack(pady=10)

def create_label(text, r):
    tk.Label(frame, text=text, bg="#2f3640", fg="white",
             font=("Arial", 10, "bold")).grid(row=r, column=0, sticky="w", pady=5)

# Name Feature
create_label("Name", 0)
name_entry = tk.Entry(frame, width=25)
name_entry.grid(row=0, column=1)

create_label("Age", 1)
age_entry = tk.Entry(frame, width=25)
age_entry.grid(row=1, column=1)

create_label("Income", 2)
income_entry = tk.Entry(frame, width=25)
income_entry.grid(row=2, column=1)

create_label("Credit Score", 3)
credit_entry = tk.Entry(frame, width=25)
credit_entry.grid(row=3, column=1)

create_label("Loan Amount", 4)
loan_entry = tk.Entry(frame, width=25)
loan_entry.grid(row=4, column=1)

create_label("Employment", 5)
employment = ttk.Combobox(frame, values=["Yes", "No"], width=22)
employment.grid(row=5, column=1)
employment.current(0)

create_label("Married", 6)
married = ttk.Combobox(frame, values=["Yes", "No"], width=22)
married.grid(row=6, column=1)
married.current(0)

# =========================
# Result Box
# =========================

result_frame = tk.Frame(root, bg="#1e272e")
result_frame.pack(pady=15)

result_box = tk.Text(
    result_frame,
    height=12,
    width=90,
    bg="#485460",
    fg="white",
    font=("Consolas", 11)
)
result_box.pack()

# =========================
# Prediction Function
# =========================

def predict():
    try:
        name = name_entry.get()

        emp = 1 if employment.get() == "Yes" else 0
        mar = 1 if married.get() == "Yes" else 0

        data = np.array([[

            int(age_entry.get()),
            float(income_entry.get()),
            int(credit_entry.get()),
            float(loan_entry.get()),
            emp,
            mar
        ]])

        data = scaler.transform(data)

        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, "SMART CREDIT APPROVAL SYSTEM\n")
        result_box.insert(tk.END, "-" * 55 + "\n\n")

        result_box.insert(tk.END, f"👤 Applicant Name: {name}\n\n")

        approvals = 0

        for name_model, model in models.items():
            pred = model.predict(data)[0]

            if pred == 1:
                result_box.insert(tk.END, f"🟢 {name_model}: APPROVED\n")
                approvals += 1
            else:
                result_box.insert(tk.END, f"🔴 {name_model}: REJECTED\n")

        result_box.insert(tk.END, "\n" + "-" * 55 + "\n")

        final = "APPROVED" if approvals >= 3 else "REJECTED"
        emoji = "🟢" if approvals >= 3 else "🔴"

        result_box.insert(tk.END, f"{emoji} FINAL DECISION: {final}\n")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# =========================
# Button
# =========================

btn = tk.Button(
    root,
    text="PREDICT LOAN",
    command=predict,
    bg="#00d2d3",
    fg="black",
    font=("Arial", 14, "bold"),
    padx=15,
    pady=5
)
btn.pack(pady=10)

# =========================
# Run App
# =========================

root.mainloop()