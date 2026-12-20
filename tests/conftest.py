import pandas as pd
import pytest

from src.train import make_pipeline, prepare_data, save_pipeline


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        'listing_id': [1, 2, 3, 4, 5],
        'snapshot_date': ['2025-03-01'] * 5,
        'latitude': [51.52, 51.48, 51.51, 51.54, 51.49],
        'longitude': [-0.12, -0.15, -0.11, -0.14, -0.16],
        'accommodates': [2, 1, 4, 6, 2],
        'bathrooms': [1, 1, 1, 2, 1],
        'bedrooms': [1, 1, 2, 3, 1],
        'beds': [1, None, 2, 5, 1],
        'minimum_nights': [2, 1, 3, 2, 1],
        'neighbourhood_cleansed': ['Camden', 'Chelsea', 'Camden', 'Camden', 'Chelsea'],
        'property_type': ['Flat', 'Flat', 'Flat', 'House', 'House'],
        'room_type': ['Entire home', 'Private room', 'Entire home', 'Entire home', 'Private room'],
        'price': [120, 65, 180, 300, 75],
    })


@pytest.fixture
def fitted_pipeline(sample_data):
    X, y = prepare_data(sample_data)
    pipeline = make_pipeline(n_estimators=5, random_state=42)
    return pipeline.fit(X, y)


@pytest.fixture
def model_path(tmp_path, fitted_pipeline):
    path = tmp_path / 'model.pkl'
    save_pipeline(fitted_pipeline, path)
    return path
