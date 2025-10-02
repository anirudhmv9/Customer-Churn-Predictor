import os
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

if len(sys.argv) != 2:
    print("⚠️ Usage: python model_training.py <path_to_raw_dataset.csv>")
    sys.exit(1)

csv_path = sys.argv[1]

df = pd.read_csv(csv_path)
if "Actual_Churn" not in df.columns:
    raise ValueError("❌ 'Actual_Churn' column not found.")

df = df.dropna(subset=["Actual_Churn"])

X = df.drop(columns=["Actual_Churn", "Predicted_Churn"], errors="ignore")
y = df["Actual_Churn"]

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() == 2 else None
)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]  

accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy:.2%}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n🧾 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print(f"\n🎯 ROC-AUC Score: {roc_auc:.2f}")

os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/churn_model.pkl")

artifacts = {
    "feature_names": list(X.columns),           
    "categorical_cols": categorical_cols,
    "numerical_cols": numerical_cols,
}
joblib.dump(artifacts, "models/artifacts.pkl")

print("💾 Saved: models/churn_model.pkl and models/artifacts.pkl")
