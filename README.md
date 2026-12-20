# Airbnb MLOps

Учебный проект по курсу ML/DLOps, НИУ ВШЭ

## Задача проекта

Предсказание стоимости аренды жилья в Лондоне на данных Inside Airbnb

Целевая переменная: price

Модель: RandomForestRegressor

## Структура проекта

```text
airbnb-mlops/
    .github/
        workflows/
            tests.yml
    notebooks/
        01_read_data.ipynb
        01_training.ipynb
        02_pipeline.ipynb
        03_mlflow.ipynb
    src/
        train.py
        api.py
    tests/
        conftest.py
        test_data.py
        test_pipeline.py
        test_api.py
    examples/
        baseline.csv
        new.csv
    app.py
    pytest.ini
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

Для работы с ноутбуками ДЗ1 необходимо создать локальный файл secretkeys.py в корне проекта с переменными KEY_ID и ACCESS_KEY

Для Docker и ноутбука ДЗ2 создайте файл `.env` в корне проекта. Подставьте свои ключи доступа к S3 в шаблон ниже.

```dotenv
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
S3_ENDPOINT=https://storage.yandexcloud.net
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
```

Файлы с ключами исключены из Git

## Ноутбуки ДЗ1

Запуск Jupyter из корня проекта:

```bash
jupyter lab
```

Порядок выполнения:

1. 01_read_data.ipynb: чтение данных из S3 с возможностью использования локальной копии.
2. 01_training.ipynb: анализ данных, предобработка и сравнение моделей LinearRegression и RandomForestRegressor.
3. 02_pipeline.ipynb: создание sklearn Pipeline, обучение и сохранение модели через pickle.

## Результаты обучения ДЗ1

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

## ДЗ2. Сравнение моделей в MLflow

В `notebooks/03_mlflow.ipynb` сравниваются четыре варианта RandomForestRegressor. Выбираем модель с наименьшей MAE

### Как запустить

1. Установите зависимости из общего `requirements.txt` в окружении Python 3.11 по инструкции выше
2. Проверьте, что в корне проекта есть `.env` с настройками из раздела «Источник данных». Для ДЗ2 достаточно этого файла
3. Из корня проекта откройте ноутбук и выполните все ячейки по порядку в этом же окружении

```bash
jupyter lab notebooks/03_mlflow.ipynb
```

### Обучение и выбор модели

В `src/train.py` подготовка признаков, сборка Pipeline, расчет метрик и сохранение модели вынесены в функции. Ноутбук импортирует `read_data`, `prepare_data`, `make_pipeline` и `evaluate`

В ДЗ2 из данных убираем `listing_id` и удаляем строки, совпадающие по оставшимся полям. Обучаем модели на мартовских данных, выбираем вариант по MAE на июньских и проверяем результат (validation) на сентябрьских

Описание эксперементов:

| Запуск | Обучающая выборка | Максимальная глубина | Целевая переменная |
|---|---|---|---|
| Базовая модель | Без цен выше 99,9-го процентиля | Без ограничения | Цена |
| Глубина 15 | Без цен выше 99,9-го процентиля | 15 | Цена |
| Полные данные | Все мартовские наблюдения после удаления дублей | Без ограничения | Цена |
| Логарифм цены | Все мартовские наблюдения после удаления дублей | Без ограничения | `log1p(price)` |

Во всех запусках лес содержит 100 деревьев. В четвертом варианте `TransformedTargetRegressor` возвращает прогноз в фунтах с помощью `expm1`

### Результаты

В ноутбуке показаны таблицы сравнения MAE, RMSE и R². Наименьшую MAE на валидации и на test показал четвертый вариант - Логариф цены.

Каждый запуск:
-  сохраняет в MLflow параметры, метрики и обученный Pipeline 
- ноутбук загружает модели обратно и проверяет совпадение прогнозов
- создаются файлы и каталоги:

    - `mlflow.db` и `mlruns/` содержат историю экспериментов и артефакты
    - `outputs/baseline.csv` и `outputs/new.csv` содержат прогнозы выбранной модели за июнь и сентябрь в колонке `prediction`

## ДЗ2. Тестирование

Из корня проекта в активированном окружении выполните

```bash
python -m pip install -r requirements.txt
pytest
```

Для тестов достаточно нескольких примеров объявлений из `tests/conftest.py`.
Файл `.env`, доступ к S3 и Docker не нужны.

- `test_data.py` проверяет чтение CSV, подготовку признаков и целевой переменной. Вместо ответа S3 передается CSV из памяти
 - `test_pipeline.py` проверяет обработку пропусков и нового района, количество прогнозов и совпадение прогнозов после сохранения и загрузки модели
 - `test_api.py` отправляет запросы на `POST /predict` через FastAPI TestClient и проверяет цену и ответ на запрос без обязательного поля

В тестах обучаем лес из пяти деревьев.

## ДЗ2. Запуск тестов в GitHub Actions

При каждом push, открытии Pull Request и добавлении в него новых коммитов
GitHub Actions запускает [Tests](.github/workflows/tests.yml).

- на Ubuntu создается окружение `airbnb-mlops` с Python 3.11
- GitHub Actions устанавливает зависимости из `requirements.txt`
- запускает `python -m pytest -v`

Для ускорения повторных запусков сохраняется кэш скачанных пакетов pip.

Результаты в [Actions → Tests](https://github.com/plotkoAE/airbnb-mlops/actions/workflows/tests.yml).

## ДЗ2. Сравнение прогнозов в Streamlit (мониторинг)

Из корня проекта в окружении Python 3.11 выполните

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

По умолчанию дашборд опказывает прогноз выбранной нами модели на данных за июнь
и сентябрь. В `examples/` лежат копии `baseline.csv` и `new.csv`

Можно выбрать «Свои CSV» на панели
и загрузить базовую и тем новую выборки. В каждом файле нужна
колонка `prediction` с ценой в фунтах за ночь. Одна строка соответствует
одному прогнозу. 

Визуализации показывают новую выборку и разницу с базовой. На первом графике
можно изменить ширину ценовых интервалов. На втором видна разница долей
в процентных пунктах по фиксированным сегментам из ноутбука.
