from io import BytesIO
from unittest.mock import patch

import pandas as pd

from src import train


def test_read_data(sample_data, monkeypatch):
    monkeypatch.setattr(train, 'S3_BUCKET', 'test-bucket')
    monkeypatch.setattr(train, 'S3_KEY', 'listings.csv')
    csv = sample_data.to_csv(index=False).encode()

    # подменяем только клиент s3, csv читает функция
    with patch('src.train.boto3.client') as client:
        s3 = client.return_value
        s3.get_object.return_value = {'Body': BytesIO(csv)}
        df = train.read_data()

    s3.get_object.assert_called_once_with(Bucket='test-bucket', Key='listings.csv')
    pd.testing.assert_frame_equal(df, sample_data)


def test_prepare_data(sample_data):
    sample_data.loc[2, 'price'] = None
    X, y = train.prepare_data(sample_data)

    expected = sample_data.drop(index=2)
    pd.testing.assert_frame_equal(X, expected.drop(columns=['listing_id', 'snapshot_date', 'price']))
    pd.testing.assert_series_equal(y, expected['price'])
