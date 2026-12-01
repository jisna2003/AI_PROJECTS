import streamlit as st
import requests

# Application title
st.title("Diabetes Prediction System")

st.write("Enter the patient details below")

# Input fields (without custom range validation)
pregnancies = st.number_input("Pregnancies", value=1)
glucose = st.number_input("Glucose", value=120.0)
blood_pressure = st.number_input("Blood Pressure", value=70.0)
skin_thickness = st.number_input("Skin Thickness", value=20.0)
insulin = st.number_input("Insulin", value=80.0)
bmi = st.number_input("BMI", value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", value=0.5)
age = st.number_input("Age", value=30)

# Prediction button
if st.button("Predict"):

    # Prepare data for FastAPI
    patient_data = {
        "pregnancies": pregnancies,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "skin_thickness": skin_thickness,
        "insulin": insulin,
        "bmi": bmi,
        "dpf": dpf,
        "age": age
    }

    try:
        # Send data to FastAPI
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=patient_data,
            timeout=10
        )

        # Convert API response to JSON
        result = response.json()

        # Successful prediction
        if response.status_code == 200:
            st.success(result["prediction"])

        # Input validation error
        elif response.status_code == 422:
            st.error("Input Validation Failed")

            for error in result["detail"]:
                field = error["loc"][-1]
                message = error["msg"]
                st.warning(f"{field}: {message}")

        # Model unavailable
        elif response.status_code == 503:
            st.error("Machine Learning model is unavailable")

        # Other server errors
        else:
            st.error(
                f"Prediction failed. Status code: {response.status_code}"
            )

    # Connection error
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI server")

    # Timeout error
    except requests.exceptions.Timeout:
        st.error("Request timed out")

    # Invalid API response
    except (ValueError, KeyError, TypeError):
        st.error("Unexpected response received from API")