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
        print(f'ошибка s3: {e}')
        raise

def main():
    df = read_data()
    
    # подготовка данных
    drop_cols = ['listing_id', 'snapshot_date']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df.dropna(subset=['price'])
    
    X = df.drop(columns=['price'])
    y = df['price']
    
    numeric_features = [
        'latitude', 'longitude', 'accommodates', 'bathrooms', 
        'bedrooms', 'beds', 'minimum_nights'
    ]
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
    X = X[numeric_features + categorical_features]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # чистим выбросы только на train
    upper = y_train.quantile(0.999)
    mask = y_train <= upper
    X_train = X_train[mask]
    y_train = y_train[mask]
    
    # создаем пайплайн
    numeric_pipe = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    
    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, numeric_features),
        ('cat', categorical_pipe, categorical_features),
    ])
    
    pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ])
    
    # обучаем
    print('начинаем обучение')
    pipeline.fit(X_train, y_train)
    
    # оцениваем
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f'MAE: {mae:.2f}')
    print(f'RMSE: {rmse:.2f}')
    print(f'R2: {r2:.4f}')
    
    # сохраняем модель в volume
    models_dir = Path(MODEL_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / 'model.pkl'
    
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
        
    print(f'модель сохранена в {model_path}')

if __name__ == '__main__':
    main()