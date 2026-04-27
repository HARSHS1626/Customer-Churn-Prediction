import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from imblearn.over_sampling import SMOTE
import os

def preprocess(df):
    print("="*50)
    print("PREPROCESSING")
    print("="*50)

    df = df.copy()

    # Step 1 — Encode binary Yes/No columns
    binary_cols = [
        'Partner', 'Dependents', 'PhoneService',
        'PaperlessBilling', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies'
    ]
    for col in binary_cols:
        df[col] = df[col].map({
            'Yes': 1, 'No': 0,
            'No phone service': 0,
            'No internet service': 0
        })

    # Step 2 — Encode gender
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    # Step 3 — Encode MultipleLines
    df['MultipleLines'] = df['MultipleLines'].map({
        'Yes': 1, 'No': 0, 'No phone service': 0
    })

    # Step 4 — Encode target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Step 5 — One hot encode multi-category columns
    df = pd.get_dummies(df,
                        columns=['InternetService',
                                 'Contract',
                                 'PaymentMethod'],
                        drop_first=True)

    print("\nColumns after encoding:", df.shape[1])
    print("Missing values:", df.isnull().sum().sum())

    # Step 6 — Separate X and y
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    print("\nFeatures shape:", X.shape)
    print("Target shape:", y.shape)
    print("Target distribution:\n", y.value_counts())

    # Step 7 — Split FIRST before scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTrain size:", X_train.shape)
    print("Test size:", X_test.shape)
    print("Train churn rate:", round(y_train.mean(), 2))
    print("Test churn rate:", round(y_test.mean(), 2))

    # Step 8 — Scale AFTER split
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Step 9 — Save scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    print("\nScaler saved to models/scaler.pkl")

    return X_train, X_test, y_train, y_test, scaler

if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    df = load_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    from imblearn.over_sampling import SMOTE

def apply_smote(X_train, y_train):
    print("="*50)
    print("HANDLING IMBALANCE — SMOTE")
    print("="*50)

    print("\nBefore SMOTE:")
    print(y_train.value_counts())
    print("Churn rate:", round(y_train.mean(), 2))

    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

    print("\nAfter SMOTE:")
    print(y_train_sm.value_counts())
    print("Churn rate:", round(y_train_sm.mean(), 2))
    print("New train size:", X_train_sm.shape)

    return X_train_sm, y_train_sm

if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    df = load_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)