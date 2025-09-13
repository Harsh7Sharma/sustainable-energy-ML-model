import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder


@st.cache_resource
def load_model():
    model = joblib.load("RandomForest_model.pkl")  # change if LinearRegression_model.pkl
    return model

model = load_model()

st.title("⚡ Energy Access Prediction App")
st.write("Predict **Access to Electricity (% of population)** using trained ML model.")


uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
   
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Uploaded Dataset Preview")
    st.write(df.head())

   
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

   
    df = df.fillna(df.median(numeric_only=True))

   
    target_col = [c for c in df.columns if "Access" in c and "electricity" in c][0]

  
    X = df.drop(target_col, axis=1)

   
    if st.button("🔮 Predict Access to Electricity"):
        predictions = model.predict(X)

        st.subheader("✅ Predictions")
        df_result = pd.DataFrame({
            "Prediction (Access to electricity %)": predictions
        })

        st.write(df_result.head(10))  # show top 10 predictions
        st.download_button(
            "📥 Download Predictions",
            df_result.to_csv(index=False).encode("utf-8"),
            "predictions.csv",
            "text/csv"
        )
