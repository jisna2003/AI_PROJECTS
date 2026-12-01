from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# Create API
app = FastAPI()

# Load model
try:
    with open("diabetes_model.pkl", "rb") as file:
        model = pickle.load(file)

    logger.info("Model loaded successfully")

except Exception:
    model = None
    logger.exception("Model loading failed")


# Input validation
class PatientData(BaseModel):
    pregnancies: int = Field(ge=0, le=20)
    glucose: float = Field(ge=0, le=200)
    blood_pressure: float = Field(ge=0, le=150)
    skin_thickness: float = Field(ge=0, le=100)
    insulin: float = Field(ge=0, le=900)
    bmi: float = Field(ge=0, le=70)
    dpf: float = Field(ge=0, le=3)
    age: int = Field(ge=1, le=120)


# Prediction API
@app.post("/predict")
def predict(data: PatientData):

    logger.info("Prediction request received")

    # Check model availability
    if model is None:
        logger.error("Model is unavailable")
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable"
        )

    # Collect input values
    input_data = [[
        data.pregnancies,
        data.glucose,
        data.blood_pressure,
        data.skin_thickness,
        data.insulin,
        data.bmi,
        data.dpf,
        data.age
    ]]

    # Prediction with error handling
    try:
        result = model.predict(input_data)

        logger.info("Prediction successful")

        if result[0] == 1:
            return {"prediction": "Diabetes Detected"}
        else:
            return {"prediction": "No Diabetes Detected"}

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )