# Airbnb MLOps

Учебный проект по курсу ML/DLOps, НИУ ВШЭ

## Задача проекта

Предсказание стоимости аренды жилья в Лондоне на данных Inside Airbnb

Целевая переменная: price

Модель: RandomForestRegressor

## Структура проекта

```text
airbnb-mlops/
    notebooks/
        01_read_data.ipynb
        01_training.ipynb
        02_pipeline.ipynb
    src/
        train.py
        api.py
    Dockerfile.train
    Dockerfile.api
    compose.yaml
    requirements.txt
    .gitignore
    README.md
```

## Окружение

Python 3.11.

```bash
conda create -n airbnb-mlops python=3.11 -y
conda activate airbnb-mlops
python -m pip install -r requirements.txt
```

## Источник данных

Данные хранятся в S3 (Yandex Object Storage)

Для работы с ноутбуками необходимо создать локальный файл secretkeys.py в корне проекта с переменными KEY_ID и ACCESS_KEY

Для запуска Docker необходимо создать файл .env:

```dotenv
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
S3_ENDPOINT=https://storage.yandexcloud.net
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
```

Файлы с ключами исключены из Git

## Ноутбуки

Запуск Jupyter из корня проекта:

```bash
jupyter lab
```

Порядок выполнения:

1. 01_read_data.ipynb: чтение данных из S3 с возможностью использования локальной копии.
2. 01_training.ipynb: анализ данных, предобработка и сравнение моделей LinearRegression и RandomForestRegressor.
3. 02_pipeline.ipynb: создание sklearn Pipeline, обучение и сохранение модели через pickle.

## Результаты обучения

| Метрика | Значение |
|---|---:|
| MAE | 62.13 |
| RMSE | 257.77 |
| R2 | 0.4901 |

Предобработка обучается только на train. Выбросы целевой переменной удаляются только из обучающей выборки

## Docker Compose

Проект содержит два сервиса:

* train: чтение данных, обучение Pipeline, расчет метрик и сохранение модели
* api: загрузка обученной модели и получение предсказаний через FastAPI

Модель хранится в общем именованном томе models_volume по пути /app/models/model.pkl

API запускается после успешного завершения обучения

## Запуск

Из корня проекта при запущенном Docker Desktop:

```bash
docker compose up --build
```

Проверка состояния контейнеров из другого терминала:

```bash
docker compose ps -a
```

После обучения контейнер train завершается с кодом 0. Контейнер api продолжает работать.

## Проверка API

Проверка состояния сервиса:

```bash
curl http://localhost:8000/health
```

Ответ:

```json
{"status":"ok","model_loaded":true}
```

Пример запроса на предсказание:

```bash
curl -i http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Пример полученного ответа:

```json
{"price":341.56136666666666}
```

Проверка некорректного запроса:

```bash
curl -i http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{}'
```

Ожидаемый код ответа: 422.

Интерактивная документация Swagger:

http://localhost:8000/docs

## Остановка

```bash
docker compose down
```

Обученная модель остается в именованном томе.

## Повторное обучение

```bash
docker compose down
docker compose up --build
```