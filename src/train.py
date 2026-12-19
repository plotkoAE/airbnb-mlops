import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# получаем нстройки из переменных окружения
S3_ENDPOINT = os.environ.get('S3_ENDPOINT', 'https://storage.yandexcloud.net')
S3_BUCKET = os.environ.get('S3_BUCKET')
S3_KEY = os.environ.get('S3_KEY')
AWS_ACCESS_KEY_ID = os.environ.get('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.environ.get('AWS_SECRET_ACCESS_KEY')
MODEL_DIR = os.environ.get('MODEL_DIR', '/app/models')


def read_data():
    # читаем данные напрямую из s3
    print(f'читаем данные из s3: {S3_BUCKET}/{S3_KEY}')
    s3 = boto3.client(
        's3',
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name='ru-central1'
    )
    try:
        response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
        df = pd.read_csv(response['Body'])
        print(f'успешно прочитано: {df.shape}')
        return df
    except (BotoCoreError, ClientError) as e:
        raise RuntimeError('Не удалось прочитать CSV из S3') from e


NUMERIC_FEATURES = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights'
]
CATEGORICAL_FEATURES = ['neighbourhood_cleansed', 'property_type', 'room_type']


def prepare_data(df):
    df = df.dropna(subset=['price'])
    return df.loc[:, NUMERIC_FEATURES + CATEGORICAL_FEATURES], df['price']


def make_pipeline(n_estimators=100, max_depth=None, random_state=42):
    numeric_pipe = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, NUMERIC_FEATURES),
        ('cat', categorical_pipe, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ('prep', preprocessor),
        ('model', RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1
        )),
    ])


def evaluate(y_true, y_pred):
    return {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': root_mean_squared_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
    }


def save_pipeline(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(pipeline, f)


def main():
    X, y = prepare_data(read_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # оставляем исходное разбиение и фильтр ДЗ1
    mask = y_train <= y_train.quantile(0.999)
    pipeline = make_pipeline()
    print('начинаем обучение')
    pipeline.fit(X_train.loc[mask], y_train.loc[mask])

    scores = evaluate(y_test, pipeline.predict(X_test))
    for name, value in scores.items():
        digits = 4 if name == 'r2' else 2
        print(f'{name.upper()}: {value:.{digits}f}')

    model_path = Path(MODEL_DIR) / 'model.pkl'
    save_pipeline(pipeline, model_path)
    print(f'модель сохранена в {model_path}')


if __name__ == '__main__':
    main()
