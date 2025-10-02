import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

def preprocess_data(filepath):
    print("🔍 Loading dataset from:", filepath)
    df = pd.read_csv(filepath)
    print("✅ Data loaded successfully with shape:", df.shape)

    print("\n🔍 Missing values before filling:\n", df.isnull().sum())
    df.ffill(inplace=True)
    print("✅ Forward filled missing values.")
    print("🧹 Remaining missing values:\n", df.isnull().sum())

    if 'Actual_Churn' not in df.columns:
        raise ValueError("❌ 'Actual_Churn' column not found in dataset.")

    categorical_cols = df.select_dtypes(include='object').columns
    print("\n🧩 Encoding categorical columns:", list(categorical_cols))

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    print("✅ Categorical columns encoded.")

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('Actual_Churn')
    print("\n📊 Scaling numerical columns:", list(numeric_cols))

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    print("✅ Numerical columns scaled.")

    os.makedirs("artifacts", exist_ok=True)
    output_path = "artifacts/cleaned_data.csv"
    df.to_csv(output_path, index=False)
    print(f"💾 Preprocessed data saved to {output_path}")

    X = df.drop(columns=['Actual_Churn', 'Predicted_Churn'], errors="ignore")
    y = df['Actual_Churn']

    os.makedirs("models", exist_ok=True)
    joblib.dump(list(X.columns), "models/training_features.pkl")

    return X, y

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("❌ Please provide dataset CSV file path.")
    else:
        preprocess_data(sys.argv[1])
