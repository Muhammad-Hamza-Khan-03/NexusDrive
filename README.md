# NexusDrive

Delivery ETA and delay-risk prediction. A FastAPI service serves two LightGBM pipelines (ETA regression and a delay classifier), with a Redis response cache and local MLflow tracking. This is a prototype.

[Portfolio case study](https://muhammadhamzakhan.vercel.app/projects/nexusdrive/) · [Dashboard repo](https://github.com/Muhammad-Hamza-Khan-03/NexusDrive-Web-frontend) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/)

## Demo

[![NexusDrive demo: pick a route, get an ETA and a delay flag](docs/media/nexusdrive-demo-preview.gif)](docs/media/nexusdrive-demo.mp4)

20-second walkthrough of the dashboard (click for the MP4). The Lahore routes are illustrative; see [Scope and limits](#scope-and-limits).

## Screenshots

| | |
|---|---|
| ![Predicted ETA of 4.02 with a Delay likely badge for Gulberg to Johar Town](docs/media/nexusdrive-eta-prediction-dashboard.png) | ![Predicted ETA of 1.48 with an On track badge for Garden Town to Gulberg](docs/media/nexusdrive-on-track-short-route.png) |
| Longer route: **Delay likely** | Short route: **On track** |
| ![Traffic, area type, live weather and route map](docs/media/nexusdrive-conditions-live-weather-route-map.png) | ![Recorded MAE, RMSE, R2, accuracy and ROC AUC](docs/media/nexusdrive-delay-risk-model-metrics.png) |
| Conditions and route | Recorded evaluation |
| ![Modal explaining how a prediction is made](docs/media/nexusdrive-how-a-prediction-is-made.png) | <img src="docs/media/nexusdrive-mobile-prediction.png" alt="Mobile layout" width="220"> |
| How a prediction is made | Mobile |

## Recorded evaluation

From [model_metadata.json](./model_metadata.json), training run of 8 September 2025:

| Metric | Value |
|---|---:|
| Regression MAE | 0.9406 |
| Regression RMSE | 1.3102 |
| Regression R² | 0.4514 |
| Delay classification accuracy | 0.7968 |
| Delay classification ROC AUC | 0.9093 |

These are saved experiment results. The error units, evaluation split and baseline were not recorded, so they are not a benchmark or a production guarantee.

## Scope and limits

- **Training data:** [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) last-mile delivery data for five Chinese cities. The model has never seen Pakistani data, so the Lahore demo is illustrative.
- **Range:** ETA rises with distance up to about 10 km, then flattens (about 4.8) with the delay flag on. Only short urban routes (roughly 25 km or less) are meaningful.
- **Traffic:** in the training data it is a time-of-day proxy (night, midday, morning rush, evening rush), not measured congestion, and it changes the ETA very little. Distance dominates.
- **Cache:** the Redis key hashes the full payload including `order_id`, so only identical requests hit it.
- **Not included:** authentication, rate limiting, monitoring, drift checks. The Airflow ETL is a separate repository and is not connected to this service.

## Architecture

![Dashboard, FastAPI, Redis cache and two LightGBM pipelines](docs/architecture/runtime.png)

Runtime, training, data-platform and business views, with Mermaid sources: [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md).

## Quick start

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/NexusDrive.git
cd NexusDrive
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

uvicorn main:app --reload          # API on :8000, docs at /docs
pytest                             # tests
mlflow server --host 127.0.0.1 --port 8080   # experiment tracking
python train_model.py              # retrain (needs the source data, see below)
```

Redis is optional locally: without it the API logs a warning and serves uncached.

**Docker**

```bash
docker-compose up --build          # API on :8000 and Redis on :6379
docker run -d -p 8000:8000 hamzakhan03/nexusdrive_fastapi:latest   # prebuilt image, no cache
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | ETA and delay flag (0 or 1) in one response |
| `GET` | `/health` | Server is up (does not check model readiness) |
| `GET` | `/cache/health` | Redis connectivity |

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "order_id": 1001, "distance_km": 8.4,
  "relative_humidity_2m (%)": 62, "cloud_cover (%)": 40,
  "wind_speed_10m (km/h)": 12, "precipitation (mm)": 0,
  "accept_hour_sin": 0.5, "accept_hour_cos": -0.87,
  "accept_dow_sin": 0.43, "accept_dow_cos": -0.9,
  "Weather_Label": "Sunny", "Traffic_Label": "Medium",
  "city": "Lahore", "aoi_type": 1}'
# {"order_id":1001,"city":"Lahore","Predicted_ETA":...,"Predicted_Delay":1}
```

## Data and labels

- **Delivery data:** [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) and the [Amazon Delivery Dataset](https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset).
- **Weather:** historical hourly data from the [Open-Meteo API](https://open-meteo.com/en/docs/historical-weather-api).
- **Weather label** (first match wins, otherwise `Cloudy`; wind in km/h, from `mock/weather_generator.py`):

| Label | Rule |
|---|---|
| Fog | humidity > 90%, low cloud > 80%, wind < 2 |
| Stormy | wind > 12, precipitation > 2 mm |
| Sandstorms | wind > 10, precipitation < 0.1 mm, humidity < 40% |
| Windy | wind 6 to 12, precipitation < 1 mm |
| Cloudy | cloud cover > 70%, precipitation < 1 mm |
| Sunny | cloud cover < 30%, daytime |

- **Traffic label** (`mock/traffic_generator.py`): `Low` 22:00 to 05:00, `High` 07:00 to 09:00, `Jam` 17:00 to 19:00, otherwise `Medium`.

## Project layout

```
main.py                 FastAPI app (/predict, /health, /cache/health)
train_model.py          training entry point
src/                    data extraction, transformation, features, outlier removal
src/modeling/           model training, MLflow logging, inference pipeline
models/                 saved regression and classification pipelines (.pkl)
mock/                   weather and traffic label generators
tests/                  inference test and feature checks
docs/                   screenshots, demo video, architecture diagrams
Dockerfile, docker-compose.yml
```

## Author

Muhammad Hamza Khan · [hamzakhan102003@gmail.com](mailto:hamzakhan102003@gmail.com)
