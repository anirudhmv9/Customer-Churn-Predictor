import sys
import pandas as pd
import joblib
import os

if len(sys.argv) != 2:
    print("⚠️ Usage: python src/predict_churn.py <path_to_csv>")
    sys.exit(1)

csv_path = sys.argv[1]

try:
    df = pd.read_csv(csv_path)

    model = joblib.load("models/churn_model.pkl")

    df = df.drop(columns=["Actual_Churn", "Predicted_Churn"], errors="ignore")

    # Predict
    predictions = model.predict(df)

    df["Predicted_Churn"] = predictions

    os.makedirs("artifacts", exist_ok=True)
    df.to_csv("artifacts/predictions.csv", index=False)
    print("✅ Predictions saved to artifacts/predictions.csv")

except Exception as e:
    print("❌ Prediction failed:")
    print(f"⚠️ {e}")
