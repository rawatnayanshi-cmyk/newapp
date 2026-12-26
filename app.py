
import os
import pickle

import pandas as pd
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)


# ==================================================
# 2. MODEL PATH AND FEATURES
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "heart_disease.pkl"
)

# Exact feature names and order used in Google Colab
FEATURES = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope"
]


# ==================================================
# 3. CATEGORICAL ENCODING
# ==================================================

SEX_MAPPING = {
    "Male": 0,
    "Female": 1
}

CHEST_PAIN_MAPPING = {
    "Atypical Angina (ATA)": 0,
    "Non-Anginal Pain (NAP)": 1,
    "Asymptomatic (ASY)": 2,
    "Typical Angina (TA)": 3
}

RESTING_ECG_MAPPING = {
    "Normal": 0,
    "ST": 1,
    "LVH": 2
}

EXERCISE_ANGINA_MAPPING = {
    "No": 0,
    "Yes": 1
}

ST_SLOPE_MAPPING = {
    "Up": 0,
    "Flat": 1,
    "Down": 2
}


# ==================================================
# 4. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "heart_disease.pkl not found. "
            "Place the model in the same folder as app.py."
        )

    if os.path.getsize(MODEL_PATH) == 0:
        raise ValueError(
            "The model file is empty. "
            "Please export the model again from Google Colab."
        )

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    if not hasattr(model, "predict"):
        raise TypeError("The uploaded file is not a valid ML model.")

    # Check feature names and order
    if hasattr(model, "feature_names_in_"):

        model_features = list(model.feature_names_in_)

        if model_features != FEATURES:
            raise ValueError(
                "The model features do not match the app features. "
                "Please check the model exported from Colab."
            )

    return model


# ==================================================
# 5. PREDICTION FUNCTION
# ==================================================

def predict_heart_disease(input_data):

    model = load_model()

    # Ensure exact feature order
    input_data = input_data[FEATURES]

    prediction = model.predict(input_data)

    probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)

        classes = list(model.classes_)

        if 1 in classes:
            probability = float(
                probabilities[0][classes.index(1)]
            )

    return int(prediction[0]), probability


# ==================================================
# 6. APPLICATION HEADER
# ==================================================

st.title("❤️ Heart Disease Prediction System")

st.markdown(
    "### Machine Learning Based Health Prediction"
)

st.write(
    "This application uses a trained Random Forest "
    "Classifier to predict heart disease from patient "
    "health attributes."
)

st.divider()


# ==================================================
# 7. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("❤️ Heart Predictor")

    st.write("Project Details")

    st.write("**Algorithm:** Random Forest Classifier")

    st.write("**Framework:** Streamlit")

    st.write("**Language:** Python")

    st.write("**Model Type:** Binary Classification")

    st.divider()

    st.caption("Machine Learning Project")


# ==================================================
# 8. CREATE TABS
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Single Prediction",
    "📁 Bulk Prediction",
    "📊 Model Information"
])


# ==================================================
# TAB 1: SINGLE PREDICTION
# ==================================================

with tab1:

    st.header("Patient Information")

    st.write("Enter the patient's health details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        # ------------------------------------------
        # PERSONAL AND MEDICAL DETAILS
        # ------------------------------------------

        with col1:

            st.subheader("Personal Information")

            age = st.number_input(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                list(SEX_MAPPING.keys())
            )

            chest_pain = st.selectbox(
                "Chest Pain Type",
                list(CHEST_PAIN_MAPPING.keys())
            )

            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=1,
                max_value=300,
                value=120
            )

            cholesterol = st.number_input(
                "Cholesterol (mg/dl)",
                min_value=1,
                max_value=700,
                value=200
            )

            fasting_bs = st.selectbox(
                "Fasting Blood Sugar",
                options=[0, 1],
                format_func=lambda x:
                    "No (0)" if x == 0 else "Yes (1)"
            )

        # ------------------------------------------
        # ADDITIONAL MEDICAL DETAILS
        # ------------------------------------------

        with col2:

            st.subheader("Additional Medical Details")

            resting_ecg = st.selectbox(
                "Resting ECG",
                list(RESTING_ECG_MAPPING.keys())
            )

            max_hr = st.number_input(
                "Maximum Heart Rate",
                min_value=1,
                max_value=250,
                value=150
            )

            exercise_angina = st.selectbox(
                "Exercise-Induced Angina",
                list(EXERCISE_ANGINA_MAPPING.keys())
            )

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=0.1
            )

            st_slope = st.selectbox(
                "ST Slope",
                list(ST_SLOPE_MAPPING.keys())
            )

        st.divider()

        submit_button = st.form_submit_button(
            "Predict Heart Disease",
            type="primary",
            width="stretch"
        )

    # ------------------------------------------
    # GENERATE SINGLE PREDICTION
    # ------------------------------------------

    if submit_button:

        try:

            # Convert user selections into
            # the same numeric encoding as Colab

            input_values = {
                "Age": age,
                "Sex": SEX_MAPPING[sex],
                "ChestPainType": CHEST_PAIN_MAPPING[chest_pain],
                "RestingBP": resting_bp,
                "Cholesterol": cholesterol,
                "FastingBS": fasting_bs,
                "RestingECG": RESTING_ECG_MAPPING[resting_ecg],
                "MaxHR": max_hr,
                "ExerciseAngina": EXERCISE_ANGINA_MAPPING[
                    exercise_angina
                ],
                "Oldpeak": oldpeak,
                "ST_Slope": ST_SLOPE_MAPPING[st_slope]
            }

            # Create DataFrame
            input_data = pd.DataFrame(
                [input_values],
                columns=FEATURES
            )

            # Predict
            prediction, probability = predict_heart_disease(
                input_data
            )

            st.divider()

            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "Prediction: Possible Heart Disease"
                )

            else:

                st.success(
                    "Prediction: No Heart Disease Detected"
                )

            if probability is not None:

                st.metric(
                    "Estimated Model Probability",
                    f"{probability * 100:.2f}%"
                )

            st.write("Input Data:")

            st.dataframe(
                input_data,
                width="stretch"
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==================================================
# TAB 2: BULK PREDICTION
# ==================================================

with tab2:

    st.header("Bulk Heart Disease Prediction")

    st.write(
        "Upload a CSV file containing multiple patient "
        "records to generate predictions."
    )

    st.info(
        "The CSV must contain all 11 model features "
        "as numeric, already encoded columns."
    )

    # ------------------------------------------
    # DOWNLOAD CSV TEMPLATE
    # ------------------------------------------

    sample_data = pd.DataFrame(
        [[
            45, 0, 0, 120, 200,
            0, 0, 150, 0, 0.0, 0
        ]],
        columns=FEATURES
    )

    csv_template = sample_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download CSV Template",
        data=csv_template,
        file_name="heart_disease_template.csv",
        mime="text/csv"
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Patient CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(f"Total Records: {len(data)}")

            st.dataframe(
                data.head(10),
                width="stretch"
            )

            missing_columns = [
                col for col in FEATURES
                if col not in data.columns
            ]

            if data.empty:

                st.error("The uploaded CSV file is empty.")

            elif missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            else:

                if st.button(
                    "Generate Bulk Predictions",
                    type="primary"
                ):

                    try:

                        # Select only model features
                        input_data = data[FEATURES].copy()

                        # Convert columns to numeric
                        for col in FEATURES:

                            input_data[col] = pd.to_numeric(
                                input_data[col],
                                errors="coerce"
                            )

                        # Check missing or invalid values
                        if input_data.isnull().any().any():

                            raise ValueError(
                                "CSV contains missing or "
                                "non-numeric feature values."
                            )

                        # Check valid binary values
                        if not input_data["Sex"].isin([0, 1]).all():
                            raise ValueError("Sex must be encoded as 0 or 1.")

                        if not input_data["FastingBS"].isin([0, 1]).all():
                            raise ValueError("FastingBS must be 0 or 1.")

                        if not input_data["ExerciseAngina"].isin([0, 1]).all():
                            raise ValueError(
                                "ExerciseAngina must be 0 or 1."
                            )

                        if not input_data["ChestPainType"].isin(
                            [0, 1, 2, 3]
                        ).all():
                            raise ValueError(
                                "ChestPainType must be 0, 1, 2 or 3."
                            )

                        if not input_data["RestingECG"].isin(
                            [0, 1, 2]
                        ).all():
                            raise ValueError(
                                "RestingECG must be 0, 1 or 2."
                            )

                        if not input_data["ST_Slope"].isin(
                            [0, 1, 2]
                        ).all():
                            raise ValueError(
                                "ST_Slope must be 0, 1 or 2."
                            )

                        # Load model
                        model = load_model()

                        # Match exact model feature order
                        if hasattr(model, "feature_names_in_"):

                            input_data = input_data[
                                list(model.feature_names_in_)
                            ]

                        # Generate predictions
                        predictions = model.predict(input_data)

                        # Prepare result table
                        results = data.copy()

                        results["Prediction"] = predictions

                        results["Prediction_Label"] = [
                            "No Heart Disease"
                            if int(p) == 0
                            else "Possible Heart Disease"
                            for p in predictions
                        ]

                        # Add probability
                        if hasattr(model, "predict_proba"):

                            probabilities = model.predict_proba(
                                input_data
                            )

                            classes = list(model.classes_)

                            if 1 in classes:

                                results[
                                    "Positive_Class_Probability"
                                ] = probabilities[
                                    :, classes.index(1)
                                ]

                        st.success(
                            "Bulk predictions generated successfully!"
                        )

                        # Summary metrics
                        total = len(results)

                        positive = sum(
                            int(p) == 1 for p in predictions
                        )

                        negative = sum(
                            int(p) == 0 for p in predictions
                        )

                        c1, c2, c3 = st.columns(3)

                        c1.metric("Total Patients", total)

                        c2.metric("Predicted Positive", positive)

                        c3.metric("Predicted Negative", negative)

                        st.subheader("Prediction Results")

                        st.dataframe(
                            results,
                            width="stretch"
                        )

                        # Download results
                        output_csv = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Prediction Results",
                            data=output_csv,
                            file_name="heart_disease_predictions.csv",
                            mime="text/csv"
                        )

                    except Exception as e:

                        st.error(
                            f"Bulk Prediction Error: {e}"
                        )

        except Exception as e:

            st.error(
                f"Unable to read CSV file: {e}"
            )


# ==================================================
# TAB 3: MODEL INFORMATION
# ==================================================

with tab3:

    st.header("Model Information")

    st.write(
        "Details about the machine learning model "
        "used in this application."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Algorithm",
            "Random Forest"
        )

        st.metric(
            "Input Features",
            len(FEATURES)
        )

    with c2:

        st.metric(
            "Prediction Type",
            "Classification"
        )

        st.metric(
            "Framework",
            "Scikit-learn"
        )

    st.divider()

    st.subheader("Model File Status")

    try:

        model = load_model()

        st.success(
            "Trained Random Forest model loaded successfully!"
        )

        if hasattr(model, "feature_names_in_"):

            st.write("Model Feature Order:")

            st.write(list(model.feature_names_in_))

        if hasattr(model, "classes_"):

            st.write("Model Classes:", list(model.classes_))

    except Exception as e:

        st.error(f"Model Status: {e}")

    st.divider()

    st.subheader("Features Used by the Model")

    st.dataframe(
        pd.DataFrame({
            "Feature Name": FEATURES
        }),
        width="stretch"
    )

    st.divider()

    st.subheader("About This Project")

    st.write(
        """
        This project demonstrates supervised machine learning
        for binary classification.

        A Random Forest Classifier is used to generate predictions
        based on 11 patient health attributes.

        The application supports individual and bulk predictions.
        """
    )

    st.subheader("Categorical Encoding")

    encoding_table = pd.DataFrame({
        "Feature": [
            "Sex",
            "ChestPainType",
            "RestingECG",
            "ExerciseAngina",
            "ST_Slope"
        ],
        "Encoding": [
            "Male=0, Female=1",
            "ATA=0, NAP=1, ASY=2, TA=3",
            "Normal=0, ST=1, LVH=2",
            "No=0, Yes=1",
            "Up=0, Flat=1, Down=2"
        ]
    })

    st.dataframe(
        encoding_table,
        width="stretch"
    )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.caption(
    "Disclaimer: This application is for educational "
    "purposes only. Its predictions are not medical "
    "diagnoses and must not be used to make medical decisions."
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn and Streamlit."
)