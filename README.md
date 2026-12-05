# Airbnb MLOps

Курсовой проект ML/DLOps, НИУ ВШЭ.

Данные: Inside Airbnb.

Задача: предсказание стоимости аренды жилья
## Окружение

Python 3.11

Создание окружения:

```bash
conda create -n airbnb-mlops python=3.11 -y
conda activate airbnb-mlops
python -m pip install -r requirements.txt
```

## Источник данных

Данные Inside Airbnb хранятся в S3.

Для подключения используется две переменные: `KEY_ID` и `ACCESS_KEY`.
from secretkeys import ACCESS_KEY, KEY_ID
В Git secretkeys.py не передается

## Чтение данных

Запуск Jupyter:

```bash
jupyter lab
```

Ноутбук: `notebooks/01_read_data.ipynb`.

При недоступности S3 происходит чтение локальной копии данных из `data/train.csv`.


## Обучение модели

Ноутбук: `notebooks/01_training.ipynb`.

Выполнены анализ данных, предобработка признаков и обучение двух моделей: LinearRegression и RandomForestRegressor.

Для оценки качества используются MAE, RMSE и R2.


## sklearn Pipeline

Ноутбук: `notebooks/02_pipeline.ipynb`.

Предобработка признаков и RandomForestRegressor объединены в единый Pipeline.

Обученный Pipeline сохраняется в `models/model.pkl` через pickle.
Проверяется совпадение предсказаний до и после сохранения модели.


## Docker Batch

Скрипт `src/train.py` выполняет чтение данных из S3, обучение Pipeline и расчет метрик.

Запуск обучения:

```bash
docker compose up --build
```

Настройки подключения к S3 передаются через файл `.env`.

Обученная модель сохраняется в `models_volume` по пути `/app/models/model.pkl`.

Результаты обучения:

* MAE: 62.13
* RMSE: 257.77
* R2: 0.4901

TODO
....
дополнить по ходу работы над проектом