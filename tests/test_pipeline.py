import pickle

import numpy as np

from src.train import prepare_data


def test_transform_and_predict(sample_data, fitted_pipeline):
    X, _ = prepare_data(sample_data)
    rows = X.loc[[0, 1]].copy()
    rows.loc[0, 'neighbourhood_cleansed'] = 'Greenwich'

    prep = fitted_pipeline.named_steps['prep']
    transformed = prep.transform(rows)
    assert np.isfinite(transformed).all()

    predictions = fitted_pipeline.predict(rows)
    assert predictions.shape == (len(rows),)
    assert np.isfinite(predictions).all()

    # если заменить пропуск медианой вручную, результат должен быть тем же
    rows.loc[1, 'beds'] = X['beds'].median()
    np.testing.assert_allclose(transformed, prep.transform(rows))


def test_save_and_load(sample_data, fitted_pipeline, model_path):
    X, _ = prepare_data(sample_data)
    with model_path.open('rb') as file:
        loaded = pickle.load(file)

    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))
