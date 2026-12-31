"""Streamlit UI for predicting student performance from tabular features."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.feature_engineering import create_derived_features
from src.preprocessing import DataPreprocessor

st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide",
)

st.title("Student Performance Prediction")
st.markdown("---")


@st.cache_resource
def load_model_components():
    """Load saved classifier, preprocessor, and schema column lists."""
    models_dir = Path(__file__).parent / "models"

    try:
        model_path = models_dir / "best_model_tuned.pkl"
        if not model_path.exists():
            model_path = models_dir / "best_model.pkl"

        model = joblib.load(model_path)
        preprocessor = DataPreprocessor.load(models_dir / "preprocessor.pkl")
        numerical_cols = joblib.load(models_dir / "numerical_cols.pkl")
        categorical_cols = joblib.load(models_dir / "categorical_cols.pkl")

        return model, preprocessor, numerical_cols, categorical_cols
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Run `python3 src/train_models.py` first to generate model artifacts.")
        return None, None, None, None


model, preprocessor, numerical_cols, categorical_cols = load_model_components()

if model is not None:
    st.sidebar.header("Student Information")

    st.sidebar.subheader("Academic Metrics")
    age = st.sidebar.slider("Age", 15, 22, 18)
    study_hours = st.sidebar.slider("Study Hours per Week", 0, 50, 20)
    attendance = st.sidebar.slider("Attendance (%)", 0, 100, 85)
    previous_grade = st.sidebar.slider("Previous Grade (%)", 0, 100, 70)
    hours_sleep = st.sidebar.slider("Hours of Sleep per Night", 4.0, 12.0, 7.0, 0.5)
    extracurricular_hours = st.sidebar.slider("Extracurricular Hours per Week", 0, 20, 5)

    st.sidebar.subheader("Personal Information")
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    parent_education = st.sidebar.selectbox(
        "Parent Education Level",
        ["High School", "Some College", "Bachelor", "Master", "PhD"],
    )
    has_internet = st.sidebar.selectbox("Has Internet Access", ["Yes", "No"])
    study_method = st.sidebar.selectbox(
        "Study Method",
        ["Self-study", "Group", "Tutor", "Online"],
    )
    transport = st.sidebar.selectbox(
        "Transportation Method",
        ["Bus", "Car", "Walk", "Bike"],
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Prediction")

        input_data = {
            "age": age,
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_grade": previous_grade,
            "hours_sleep": hours_sleep,
            "extracurricular_hours": extracurricular_hours,
            "gender": gender,
            "parent_education": parent_education,
            "has_internet": has_internet,
            "study_method": study_method,
            "transport": transport,
        }

        input_df = create_derived_features(pd.DataFrame([input_data]))
        input_processed = preprocessor.transform(
            input_df,
            numerical_cols,
            categorical_cols,
        )

        if st.button("Predict Performance", type="primary", use_container_width=True):
            prediction = model.predict(input_processed)[0]
            probabilities = model.predict_proba(input_processed)[0]
            classes = model.classes_

            st.success(f"**Predicted Performance Category: {prediction}**")

            st.subheader("Prediction Probabilities")
            prob_df = pd.DataFrame({
                "Category": classes,
                "Probability": probabilities,
            }).sort_values("Probability", ascending=False)

            st.bar_chart(prob_df.set_index("Category"))

            st.subheader("Explanation")

            if hasattr(model, "feature_importances_"):
                feature_importance = pd.DataFrame({
                    "Feature": input_processed.columns,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False)

                st.write("**Top Contributing Factors:**")
                for _, row in feature_importance.head(5).iterrows():
                    st.write(f"- {row['Feature']}: {row['Importance']:.3f}")

            insights = []
            if attendance >= 90:
                insights.append("High attendance (90%+): strong positive factor")
            elif attendance < 70:
                insights.append("Low attendance (<70%): may negatively impact performance")

            if study_hours >= 30:
                insights.append("High weekly study hours (30+): strong commitment")
            elif study_hours < 15:
                insights.append("Low weekly study hours (<15): consider increasing study time")

            if previous_grade >= 80:
                insights.append("Strong previous academic performance (80%+)")
            elif previous_grade < 60:
                insights.append("Previous grades below 60%: may need extra support")

            if 7 <= hours_sleep <= 9:
                insights.append("Sleep duration within 7-9h target range")
            elif hours_sleep < 6:
                insights.append("Insufficient sleep (<6h): may affect performance")

            if insights:
                st.write("**Input Summary Notes:**")
                for insight in insights:
                    st.write(f"- {insight}")

    with col2:
        st.subheader("Input Summary")
        st.json(input_data)

        st.subheader("About")
        st.info(
            "Predicts discrete performance tier from academic metrics, lifestyle habits, "
            "and demographic inputs using models trained on a synthetic dataset."
        )

        st.subheader("Performance Categories")
        categories = {
            "Excellent": "80-100%",
            "Good": "70-79%",
            "Average": "60-69%",
            "Below Average": "50-59%",
            "Poor": "Below 50%",
        }
        for cat, score in categories.items():
            st.write(f"**{cat}**: {score}")

else:
    st.warning("Model artifacts not found. Run `python3 src/train_models.py` first.")
