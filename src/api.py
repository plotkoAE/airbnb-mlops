import os
import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, FiniteFloat

MODEL_DIR = Path(os.environ.get('MODEL_DIR', '/app/models'))
MODEL_PATH = MODEL_DIR / 'model.pkl'


# загружаем модель при старте
@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open('rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title='Airbnb API', lifespan=lifespan)


# описываем входные признаки
class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: FiniteFloat
    bedrooms: FiniteFloat
    beds: FiniteFloat
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionOutput(BaseModel):
    price: float


# проверяем состояние сервиса
@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model_loaded': hasattr(app.state, 'model')
    }


# получаем предсказание
@app.post('/predict', response_model=PredictionOutput)
def predict(data: AirbnbInput):
    row = pd.DataFrame([data.model_dump()])
    prediction = app.state.model.predict(row)

    return {'price': float(prediction[0])}