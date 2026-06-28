from preprocessing import load_data

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import accuracy_score
import joblib

# Load Data
X_train, X_test, y_train, y_test, scaler = load_data()

# Create Models
models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": CalibratedClassifierCV(SVC(), ensemble=False)
}

# Train Models
for name, model in models.items():

    print("\n===================================")
    print(name)
    print("===================================")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f}%")

    # Save Model
    file_name = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, "models/" + file_name)

    print("Model Saved Successfully")

# Save Scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nScaler Saved Successfully!")
print("All Models Trained Successfully!")