from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

# Load model
model_package = joblib.load('C:\Users\rendy\OneDrive\Documents\Kuliah Rafa\projectporto\Diabetes_prediction\diabetes_model_package.pkl')
model = model_package['model']
scaler = model_package['scaler']
feature_names = model_package['feature_names']

#Buat fastapi app
app = FastAPI(
    title="Diabetes Prediction API",
    description='Predict diabetes risk using machine learning',
    version="1.0.0"

)

#Define req model
class DiabetesInput(BaseModel):
    """Input data for diabetes prediction"""
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

    class Config:
        example = {
            "Pregnancies": 6,
            "Glucose": 148,
            "BloodPressure": 72,
            "SkinThickness": 35,
            "Insulin": 0,
            "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.627,
            "Age": 50
        }

#Model respone
class PredictionOutput(BaseModel):
    """Output data from prediction"""
    prediction: int
    prediction_label: str
    probability_no_diabetes: float
    probability_diabetes: float
    confidence: float

#Route
@app.get("/")
def read_root():
    """Root endpoint"""
    return {
        "message": "Diabetes Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionOutput)
def predict_diabetes(input_data: DiabetesInput):
    features = np.array([[
        input_data.Pregnancies,
        input_data.Glucose,
        input_data.BloodPressure,
        input_data.SkinThickness,
        input_data.Insulin,
        input_data.BMI,
        input_data.DiabetesPedigreeFunction,
        input_data.Age
    ]])
    
    features_scaled = scaler.transform(features)
    prediction_proba = model.predict_proba(features_scaled)[0]
    
    # DEBUG: Print probability
    print(f"DEBUG - Probability: {prediction_proba}")
    print(f"DEBUG - Prob Diabetes: {prediction_proba[1]}")
    
    # NEW THRESHOLD: 0.
    threshold = 0.25
    prediction = 1 if prediction_proba[1] >= threshold else 0
    
    print(f"DEBUG - Threshold: {threshold}")
    print(f"DEBUG - Prediction: {prediction}")
    
    confidence = max(prediction_proba)
    
    return PredictionOutput(
        prediction=int(prediction),
        prediction_label="Diabetes" if prediction == 1 else "No Diabetes",
        probability_no_diabetes=float(prediction_proba[0]),
        probability_diabetes=float(prediction_proba[1]),
        confidence=float(confidence)
    )
@app.post("/batch_predict")
def batch_predict(inputs: list[DiabetesInput]):
    """
    Predict for multiple patients at once
    """
    results = []
    
    for input_data in inputs:
        features = np.array([[
            input_data.Pregnancies,
            input_data.Glucose,
            input_data.BloodPressure,
            input_data.SkinThickness,
            input_data.Insulin,
            input_data.BMI,
            input_data.DiabetesPedigreeFunction,
            input_data.Age
        ]])
        
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        results.append({
            "prediction": int(prediction),
            "prediction_label": "Diabetes" if prediction == 1 else "No Diabetes",
            "probability_diabetes": float(prediction_proba[1]),
            "confidence": float(max(prediction_proba))
        })
    
    return {"results": results, "total": len(results)}


#run app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)