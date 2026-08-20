import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load model and encoders
@st.cache_resource
def load_artifacts():
    model = joblib.load('xgb_model.joblib')
    le_month = joblib.load('le_month.joblib')
    le_visitor = joblib.load('le_visitor.joblib')
    return model, le_month, le_visitor

model, le_month, le_visitor = load_artifacts()

st.set_page_config(page_title="Shopper Intention Predictor", layout="wide")
st.title("🛒 Online Shoppers Purchasing Intention Prediction")

st.sidebar.header("Upload your input CSV file")
uploaded_file = st.sidebar.file_uploader("Upload CSV with shopper features", type=["csv"])

if uploaded_file is not None:
    # Read data
    input_df = pd.read_csv(uploaded_file)
    st.write("### Input Data Preview", input_df.head())

    # Preprocess features (apply encoding if data is raw strings)
    processed_df = input_df.copy()
    if 'Month' in processed_df.columns and processed_df['Month'].dtype == 'object':
        processed_df['Month'] = le_month.transform(processed_df['Month'])
    if 'VisitorType' in processed_df.columns and processed_df['VisitorType'].dtype == 'object':
        processed_df['VisitorType'] = le_visitor.transform(processed_df['VisitorType'])

    # Make predictions directly on unscaled data for XGBoost
    predictions = model.predict(processed_df)
    prediction_probs = model.predict_proba(processed_df)[:, 1]

    # Append results to dataframe
    results_df = input_df.copy()
    results_df['Predicted Purchase'] = ["Yes" if p == 1 else "No" for p in predictions]
    results_df['Purchase Probability'] = prediction_probs.round(4)

    st.write("### Prediction Results", results_df)

    # Provide CSV download of results
    csv = results_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download Predictions", data=csv, file_name="predictions.csv", mime="text/csv")

    # SHAP Explainability
    st.write("---")
    st.write("### Model Explainability (SHAP)")
    if st.button("Generate SHAP Summary Plot"):
        with st.spinner("Calculating SHAP values..."):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(processed_df)

            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_values, processed_df, feature_names=processed_df.columns, show=False)
            st.pyplot(fig)
else:
    st.info("Awaiting CSV file to be uploaded. You can use the `sample_input.csv` provided in the package to test the app.")
