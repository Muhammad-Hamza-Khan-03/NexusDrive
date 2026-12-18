# NexusDrive: delivery ETA and delay-risk prediction API

NexusDrive is a machine learning API that predicts how long a last-mile delivery will take (ETA) and whether it is likely to be late. It is a Python FastAPI service that serves two LightGBM models (a regressor for the ETA, a classifier for delay risk), caches responses in Redis, and tracks training runs in MLflow. It is a working prototype, built end to end by one developer, with a React dashboard and an Apache Airflow ETL pipeline in sibling repositories.

**Topics:** machine learning · MLOps · model serving · FastAPI · LightGBM · XGBoost · scikit-learn · MLflow · Redis · Docker · GitHub Actions · logistics · ETA prediction · regression · classification

[Dashboard repo](https://github.com/Muhammad-Hamza-Khan-03/NexusDrive-Web-frontend) · [ETL pipeline repo](https://github.com/Muhammad-Hamza-Khan-03/NexusDrive-ETL-pipeline-Airflow) · [Architecture notes](docs/architecture/ARCHITECTURE.md)

[![NexusDrive demo: pick a route, get an ETA and a delay flag](docs/media/nexusdrive-demo-preview.gif)](docs/media/nexusdrive-demo.mp4)

## What it does

- Takes one delivery (distance, weather, traffic label, area type, time of day) and returns a predicted ETA and a delay flag (0 or 1) in one call.
- Validates every request with Pydantic before it reaches the model.
- Caches identical requests in Redis for 5 minutes. Measured locally: 19 ms on a cache miss, 2.5 ms on a hit.
- Keeps running without Redis: it logs a warning and serves uncached.
- Retrains from raw data with one command and logs parameters, metrics and model files to MLflow.

## Architecture

```mermaid
flowchart LR
  subgraph Training["Training (offline)"]
    data[("LaDe + Amazon delivery data<br/>Open-Meteo weather")] --> prep["Clean, label, engineer features"]
    prep --> cand["Train XGBoost and LightGBM"]
    cand --> best["Keep best model per task"]
    best --> mlflow[("MLflow runs")]
    best --> pkl[("models/*.pkl")]
  end
  subgraph Serving["Serving (online)"]
    client["Dashboard or any HTTP client"] -->|POST /predict| api["FastAPI + Pydantic"]
    api <-->|"lookup / store, TTL 300 s"| redis[("Redis")]
    api -->|cache miss| pipe["Inference pipeline"]
    pipe --> reg["LightGBM regressor: ETA"]
    pipe --> clf["LightGBM classifier: delay flag"]
  end
  pkl --> pipe
```

Training and serving are separate. `train_model.py` builds the model files; `main.py` only loads them. That keeps the API small and makes model updates a file swap. More views (data platform, business flow) are in [docs/architecture](docs/architecture/ARCHITECTURE.md).

## Tech stack

| Layer | Tools |
|---|---|
| API | Python 3.11, FastAPI, Pydantic, Uvicorn |
| Models | LightGBM (chosen), XGBoost (compared), scikit-learn pipelines and preprocessing |
| Experiment tracking | MLflow (local file store) |
| Caching | Redis (async client, SHA-256 request keys) |
| Testing | pytest |
| Packaging and CI | Docker, Docker Compose, GitHub Actions (builds and pushes the image to Docker Hub) |
| Data | pandas, NumPy, Open-Meteo historical weather API |

## How it works

1. **Data.** Delivery records from [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) (five Chinese cities) and the [Amazon Delivery Dataset](https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset) are joined with hourly weather from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api).
2. **Labels.** Weather and traffic labels are rule-based so the dashboard can rebuild them from live data:
   - Weather (`mock/weather_generator.py`, first match wins, otherwise `Cloudy`): Fog, Stormy, Sandstorms, Windy, Cloudy, Sunny, from humidity, cloud cover, wind and rain thresholds.
   - Traffic (`mock/traffic_generator.py`): `Low` 22:00 to 05:00, `High` 07:00 to 09:00, `Jam` 17:00 to 19:00, otherwise `Medium`. This is a time-of-day proxy, not measured congestion.
3. **Features.** Distance, weather numbers, the two labels, city, area type, and hour and day of week encoded as sine and cosine so 23:00 and 00:00 sit close together.
4. **Training.** XGBoost and LightGBM are trained for both tasks; LightGBM scored best on both and is saved with its preprocessor as one scikit-learn pipeline per task.
5. **Serving.** `/predict` hashes the request, checks Redis, and on a miss runs both pipelines and stores the result.

## Recorded results

From [model_metadata.json](model_metadata.json), training run of 8 September 2025:

| Task | Metric | Value |
|---|---|---:|
| ETA regression | MAE | 0.94 |
| ETA regression | RMSE | 1.31 |
| ETA regression | R² | 0.45 |
| Delay classification | Accuracy | 79.7% |
| Delay classification | ROC AUC | 0.91 |

The error units, evaluation split and baseline were not recorded, so read these as indicative, not as a benchmark.

## Run it locally

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/NexusDrive.git
cd NexusDrive
docker-compose up --build        # API on :8000, Redis on :6379
```

Without Docker:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload        # interactive docs at http://localhost:8000/docs
pytest                           # tests
python train_model.py            # retrain (needs the source data)
mlflow ui --port 8080            # browse experiment runs
```

Prebuilt image (no cache): `docker run -p 8000:8000 hamzakhan03/nexusdrive_fastapi:latest`

## API

| Method | Endpoint | Returns |
|---|---|---|
| `POST` | `/predict` | ETA and delay flag for one delivery |
| `GET` | `/health` | Server is up (does not check the models) |
| `GET` | `/cache/health` | Redis is reachable |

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

## Limits

- The model has never seen Pakistani data, so the Lahore routes in the demo are illustrative.
- ETA rises with distance up to about 10 km, then flattens. Only short urban routes (about 25 km or less) give meaningful output.
- Traffic barely changes the ETA because in the training data it is only a time-of-day proxy. Distance dominates.
- The cache key includes `order_id`, so only exact repeats hit the cache.
- No authentication, rate limiting, monitoring or drift checks. CORS allows localhost only.
- The Airflow ETL repository is not connected to this service.

## Screenshots

| | |
|---|---|
| ![Predicted ETA with a Delay likely badge](docs/media/nexusdrive-eta-prediction-dashboard.png) | ![Traffic, area type, live weather and route map](docs/media/nexusdrive-conditions-live-weather-route-map.png) |
| Longer route flagged as likely delayed | Conditions and route inputs |

## Project layout

```
main.py                 FastAPI app (/predict, /health, /cache/health)
train_model.py          training entry point
src/                    extraction, transformation, feature engineering, outlier removal
src/modeling/           model training, MLflow logging, inference pipeline
models/                 saved regression and classification pipelines (.pkl)
mock/                   weather and traffic label rules
tests/                  inference test and feature checks
docs/                   screenshots, demo video, architecture diagrams
```

## What this project shows

- Designing a REST API for model inference with request validation and a cache layer.
- Comparing gradient boosting models and keeping the training code reproducible with MLflow.
- Writing feature engineering that the frontend can reproduce at request time (same label rules on both sides).
- Containerising a Python service and building the image in CI.
- Stating model limits plainly instead of overclaiming accuracy.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
