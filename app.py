from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "AWS ML Demo"}

@app.post("/predict")
def predict(features: list[float]):
    pred = model.predict([features])
    return {"prediction": int(pred[0])}