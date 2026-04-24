import streamlit as st 
import requests
from sklearn.datasets import load_breast_cancer 

st.title("Breast Cancer Classer")

page = st.sidebar.radio("Select page:", 
                        ["Make Prediction", "Feature Info", "About"])

data = load_breast_cancer() 

if page == "Make Prediction":
    st.header("Make a Prediction")

    input_method = st.radio("Choose input:", ["Sample Data", "Manual Input"])

    if input_method == "Sample Data":
        features = list(data.data[0])
        st.write(f"Loaded sample (30 features)")
    else:
        features = []
        cols = st.columns(5)
        for i in range(30):
            with cols[i % 5]:
                val = st.number_input(f"F{i+1}", 0.0, key = f"f{i}")
                features.append(val)

    if st.button("Predict", use_container_width=True):
        try:
            response = requests.post(
                "http://localhost:8000/predict",
                json = {"features": features},
                timeout = 5
            )
            result = response.json()

            col1, col2 = st.columns(2)
            with col1:
                if result["prediction"] == "malignant":
                    st.error(f"**{result['prediction'].upper()}**")
                else:
                    st.success(f"**{result['prediction'].upper()}**")
            with col2:
                probs = result["probabilities"]
                conf = max(probs.values()) * 100
                st.metric("Confidence", f"{conf:.1f}%")

            st.bar_chart(probs)

        except:
            st.error("FastAPI not running. Run: uvicorn main:app --reload")

elif page == "Feature Info":
    st.header("Featureы (30)")
    for i, name in enumerate(data.feature_names):
        st.write(f"{i+1}. {name}")

    st.metric("Dataset Samples", len(data.data))
    st.metric("Classes", 2)

else:
    st.header("About")
    st.markdown("""
    - **Model**: RandomForest
    - **Dataset**: Breast Cancer Wisconsin
    - **Samples**: 569 (455 train, 114 test)
    - **API**: http://localhost:8000/docs
    - **MLflow**: mlflow ui
    """)