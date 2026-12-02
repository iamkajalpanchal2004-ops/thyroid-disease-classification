
import streamlit as st
import pandas as pd
import joblib

# Load trained model
data = joblib.load("thyroid_model.joblib")

model = data["model"]
scaler = data["scaler"]
model_name = data["model_name"]
feature_columns = data["feature_columns"]

st.set_page_config(
    page_title="Thyroid Classification",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Thyroid Disease Classification")
st.subheader("Machine Learning Based Classification System")

st.info(
    "Educational project: This application demonstrates "
    "machine learning classification and is not a medical diagnosis tool."
)

st.write("### Project Information")

col1, col2, col3 = st.columns(3)

col1.metric("Input Features", "21")
col2.metric("ML Classes", "3")
col3.metric("Selected Model", model_name)

st.divider()

st.write("### Upload Patient Data (CSV)")

uploaded_file = st.file_uploader(
    "Upload CSV file containing 21 input features",
    type=["csv"]
)

if uploaded_file is not None:

    input_df = pd.read_csv(uploaded_file)

    if list(input_df.columns) == feature_columns:

        if st.button("Predict Thyroid Class"):

            if model_name == "Logistic Regression":
                scaled_data = scaler.transform(input_df)
                predictions = model.predict(scaled_data)
            else:
                predictions = model.predict(input_df)

            result = input_df.copy()
            result["Predicted_Class"] = predictions

            st.success("Classification completed!")

            st.dataframe(result)

            st.download_button(
                "Download Results",
                result.to_csv(index=False),
                "thyroid_predictions.csv",
                "text/csv"
            )

    else:
        st.error(
            "CSV must contain exactly the 21 feature columns "
            "in the correct order."
        )

st.divider()

st.caption("Developed as an academic AI & Machine Learning mini project.")
