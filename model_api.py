import pandas
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

app = FastAPI()

class InputVariable(BaseModel):
    Area: int
    Perimeter: float
    Major_Axis_Length: float
    Minor_Axis_Length: float
    Convex_Area: int
    Equiv_Diameter: float
    Eccentricity: float
    Solidity: float
    Extent: float
    Roundness: float
    Aspect_Ration: float
    Compactness: float


@app.get("/")
def home():
    return {"message": "Welcome to the Machine Learning Fast API"}


@app.post("/predict")
def predict_(data: InputVariable):

    input_data = pandas.DataFrame([{
        'Area': data.Area,
        'Perimeter': data.Perimeter,
        'Major_Axis_Length': data.Major_Axis_Length,
        'Minor_Axis_Length': data.Minor_Axis_Length,
        'Convex_Area': data.Convex_Area,
        'Equiv_Diameter': data.Equiv_Diameter,
        'Eccentricity': data.Eccentricity,
        'Solidity': data.Solidity,
        'Extent': data.Extent,
        'Roundness': data.Roundness,
        'Aspect_Ration': data.Aspect_Ration,
        'Compactness': data.Compactness
    }])

    prediction = model.predict(input_data)

    predicted_class = encoder.inverse_transform(prediction)

    return {
        "prediction": predicted_class[0]
    }