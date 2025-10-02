import os
import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="OTT Churn Predictor", layout="wide")

@st.cache_resource
def load_model_and_artifacts(model_path="models/churn_model.pkl", artifacts_path="models/artifacts.pkl"):
    if not os.path.exists(model_path):
        st.error("Model not found. Train the model first.")
        return None, None
    model = joblib.load(model_path)
    artifacts = joblib.load(artifacts_path) if os.path.exists(artifacts_path) else {
        "feature_names": [],
        "categorical_cols": [],
        "numerical_cols": []
    }
    return model, artifacts

model, artifacts = load_model_and_artifacts()
if model is None:
    st.stop()

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

st.title("🎬 OTT Customer Churn Predictor")
st.caption("Uses a single sklearn Pipeline (OneHotEncoder + StandardScaler + RandomForest). Raw inputs are transformed inside the pipeline.")

st.sidebar.header("Options")
show_shap = st.sidebar.checkbox("Show SHAP explanations", value=True)

def explain_with_shap(raw_df):
    try:
        Xt = preprocessor.transform(raw_df)
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer(Xt)
        return Xt, shap_values
    except Exception as e:
        st.warning(f"SHAP explanation failed: {e}")
        return None, None


st.header("1) Upload CSV (batch predictions)")
uploaded = st.file_uploader("Upload CSV file with the SAME raw columns used in training", type=["csv"])

if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
    st.subheader("Preview")
    st.dataframe(df_raw.head())

    try:
        preds = model.predict(df_raw)
        probs = model.predict_proba(df_raw)[:, 1] if hasattr(model, "predict_proba") else None
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    out = df_raw.copy()
    out["churn_pred"] = preds
    if probs is not None:
        out["churn_prob"] = probs

    st.subheader("Predictions (head)")
    st.dataframe(out.head())

    st.metric("Total rows", len(out))
    st.metric("Predicted Churn Rate", f"{out['churn_pred'].mean():.2%}")

    st.download_button("Download predictions CSV", out.to_csv(index=False).encode("utf-8"), "churn_predictions.csv")

    if show_shap:
        st.subheader("SHAP explanations (batch)")
        with st.spinner("Computing SHAP values..."):
            Xt, shap_values = explain_with_shap(df_raw)
            if shap_values is not None:
                fig = plt.figure(figsize=(9, 6))
                shap.summary_plot(shap_values, Xt, show=False)
                st.pyplot(fig)
                plt.clf()


st.header("2) Manual Input (single user)")

with st.form("single_user_form"):
    row = {}

    for col in artifacts.get("numerical_cols", []):
        row[col] = st.number_input(col, value=0.0)

    cat_cols = artifacts.get("categorical_cols", [])
    try:
        enc = preprocessor.named_transformers_["cat"]
        for i, col in enumerate(cat_cols):
            choices = list(enc.categories_[i])
            row[col] = st.selectbox(col, choices)
    except Exception:
        for col in cat_cols:
            row[col] = st.text_input(col, value="")

    submitted = st.form_submit_button("Predict single user")

if submitted:
    X_single = pd.DataFrame([row])  

    try:
        pred = int(model.predict(X_single)[0])
        prob = float(model.predict_proba(X_single)[:, 1][0]) if hasattr(model, "predict_proba") else None

        if pred == 1:
            st.error(f"⚠️ Likely to churn (Probability: {prob:.2f})")
        else:
            st.success(f"✅ Not likely to churn (Probability: {prob:.2f})")

        if show_shap:
            Xt, shap_vals = explain_with_shap(X_single)
            if shap_vals is not None:
                if isinstance(shap_vals, list) and len(shap_vals) == 2:
                    shap_to_plot = shap_vals[1][0]
                elif len(shap_vals.shape) == 3:
                    shap_to_plot = shap_vals[0, :, 1]
                else:
                    shap_to_plot = shap_vals[0]

                fig = plt.figure(figsize=(7, 3))
                shap.plots.waterfall(shap_to_plot, show=False)
                st.pyplot(fig)
                plt.clf()

    except Exception as e:
        st.error(f"Prediction error: {e}")
