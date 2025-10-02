🎬 OTT Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a user of an OTT/Streaming platform (e.g., Netflix, Spotify) is likely to churn (leave the service).
The project includes robust data preprocessing, model training, evaluation, prediction pipeline, and an interactive Streamlit dashboard with SHAP-based explainability.

🚀 Features

📊 Data Preprocessing: Handles missing values, encodes categorical features, and scales numerical data.

🤖 Model Training: Uses Scikit-learn Pipelines with preprocessing (OneHotEncoder + StandardScaler) and RandomForestClassifier.

✅ Model Evaluation: Outputs accuracy, confusion matrix, classification report, and ROC-AUC score.

🔮 Prediction Script: CLI script (predict_churn.py) that predicts churn for new datasets and saves results to CSV.

🌐 Streamlit App: Interactive web dashboard for batch predictions via CSV upload and manual single-user prediction.

🧾 Explainability: Integrates SHAP to interpret model predictions and visualize feature importance.
