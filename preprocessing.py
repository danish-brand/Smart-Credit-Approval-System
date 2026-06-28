 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data():

    # ===========================
    # Load Dataset
    # ===========================
    df = pd.read_csv("dataset/credit_data1.csv")

    print("========== DATASET ==========")
    print(df.head())

    print("\n========== INFO ==========")
    print(df.info())

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    # ===========================
    # Encode Categorical Columns
    # ===========================

    encoder = LabelEncoder()

    df["Employment"] = encoder.fit_transform(df["Employment"])
    df["Married"] = encoder.fit_transform(df["Married"])
    print(df.head())

    X = df.drop("LoanApproved", axis=1)
    y = df["LoanApproved"]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
    return X_train, X_test, y_train, y_test, scaler
if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler = load_data()

    print("\n========== DATA SHAPES ==========")

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)
    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)
    