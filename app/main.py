from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle
import os

# Load model

BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "model.pkl")
category_path = os.path.join(BASE_DIR, "Category_RF.pkl")

with open(model_path,"rb") as f:
    model = pickle.load(f)


### Loading category label map
try:
    with open(category_path,"rb") as f:
        Category_RF = pickle.load(f)
except:
    Category_RF = ["Setosa", "Versicolor","Virginica"]

# Define request schema

class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

app = FastAPI()

@app.post("/predict")
def predict(data:IrisData):
    features = np.array([[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]])
    prediction = model.predict(features)[0]
    label = Category_RF[int(prediction) if Category_RF else str(prediction)]
    return {"prediction": int(prediction), "label":label}

