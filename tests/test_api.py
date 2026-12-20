import pytest
from fastapi.testclient import TestClient

from src import api
from src.train import prepare_data


@pytest.fixture
def client(monkeypatch, model_path):
    # при запуске api загружает модель из папки
    monkeypatch.setattr(api, 'MODEL_PATH', model_path)
    monkeypatch.setattr(api.app.state, 'model', None, raising=False)
    with TestClient(api.app) as test_client:
        yield test_client


def test_predict(client, sample_data, fitted_pipeline):
    X, _ = prepare_data(sample_data)
    row = X.loc[[0]]
    response = client.post('/predict', json=row.iloc[0].to_dict())

    assert response.status_code == 200
    assert response.json()['price'] == pytest.approx(fitted_pipeline.predict(row)[0])


def test_predict_without_beds(client, sample_data):
    X, _ = prepare_data(sample_data)
    row = X.loc[0].drop('beds').to_dict()
    response = client.post('/predict', json=row)

    assert response.status_code == 422
    assert response.json()['detail'][0]['loc'] == ['body', 'beds']
