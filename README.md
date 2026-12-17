# 🚚 NexusDrive
### Delivery ETA regression and delay-risk classification

A FastAPI prototype for delivery ETA regression and delay-risk classification, with Pydantic request validation, Redis inference caching, Docker Compose and local MLflow tracking.

The training scripts assemble delivery and weather data, derive features, handle outliers using the interquartile range, and compare tree-based regression and classification models, including XGBoost and LightGBM. Artifacts feed a `POST /predict` endpoint that returns ETA and delay risk. `GET /health` confirms that the server responds; it does not check model readiness.

---

## Recorded evaluation

The repository's [model_metadata.json](./model_metadata.json) records training on **8 September 2025**:

| Metric | Recorded value |
|---|---:|
| Regression MAE | 0.9406 |
| Regression RMSE | 1.3102 |
| Regression R² | 0.4514 |
| Delay classification accuracy | 0.7968 |
| Delay classification ROC AUC | 0.9093 |

These are saved experiment results, not a new benchmark or production guarantee. The metadata does not record error units, the evaluation split, or a baseline. Read the training pipeline alongside the artifact before interpreting the results.

[Portfolio case study](https://muhammadhamzakhan.vercel.app/projects/nexusdrive/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/)

## Demo

[![NexusDrive demo: pick a route, get an ETA and a delay flag](docs/media/nexusdrive-demo-preview.gif)](docs/media/nexusdrive-demo.mp4)

*20-second walkthrough of the running dashboard (click for the full-quality MP4). Illustrative Lahore neighbourhood routes; see [Scope and limits](#scope-and-limits).*

The dashboard lives in [NexusDrive-Web-frontend](https://github.com/Muhammad-Hamza-Khan-03/NexusDrive-Web-frontend) (redesigned single-page dashboard, now on `main`). It calls this service's `POST /predict`.

## Screenshots

| | |
|---|---|
| ![Dashboard with a predicted ETA of 4.02 and a Delay likely badge for a Gulberg to Johar Town route](docs/media/nexusdrive-eta-prediction-dashboard.png) | ![Dashboard with a predicted ETA of 1.48 and an On track badge for a short Garden Town to Gulberg route](docs/media/nexusdrive-on-track-short-route.png) |
| A longer route: ETA and **Delay likely** | A short hop: ETA and **On track** |
| ![Conditions section with traffic, area type, live weather from Open-Meteo and a map](docs/media/nexusdrive-conditions-live-weather-route-map.png) | ![Model section with recorded MAE, RMSE, R2, accuracy and ROC AUC](docs/media/nexusdrive-delay-risk-model-metrics.png) |
| Conditions, live weather and route map | Recorded evaluation of the saved models |
| ![Modal explaining how a prediction is made, including labels and scope](docs/media/nexusdrive-how-a-prediction-is-made.png) | <img src="docs/media/nexusdrive-mobile-prediction.png" alt="Mobile layout of the dashboard" width="220"> |
| How a prediction is made | Mobile layout |

## Architecture

![Runtime architecture: dashboard, FastAPI, Redis cache and two LightGBM pipelines](docs/architecture/runtime.png)

Runtime, training, data-platform and business views, with editable Mermaid sources, are in [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md).

## Scope and limits

NexusDrive is a prototype, not a production service. Read these before relying on its numbers:

- **Training data:** the models were trained on [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) last-mile delivery data for five **Chinese** cities. The Lahore routes in the demo are illustrative; the model has never seen Pakistani data.
- **Range:** ETA rises with distance up to roughly 10 km and then flattens (about 4.8) with the delay flag on, so only short urban routes (about 25 km or less) are meaningful.
- **Traffic:** in the training data, "traffic" is a time-of-day proxy (night, midday, morning rush, evening rush), not measured congestion, and it changes the ETA very little. Distance dominates.
- **Units and evaluation:** ETA units, the evaluation split and a baseline were not recorded (see the metrics table above); R2 is 0.45.
- **Cache:** the Redis key includes `order_id`, so only identical requests hit it.
- **Not included:** authentication, rate limiting, monitoring, drift checks. The Airflow ETL is a separate prototype repository and is not connected to this service.

---

## 🧠 Project Overview

**Core Features:**
- Predict delivery ETA using regression models.
- Classify delivery delay risk with a LightGBM classifier (binary: on track / delay likely).
- Cache repeated inferences using Redis (5-minute TTL, keyed on the full request payload).
- Track and compare model performance with MLflow.
- Containerized for seamless deployment (FastAPI + Redis).
- Includes repository tests for inference and training behavior.

---

## 🧩 Datasets

| Dataset | Source | Description |
|----------|---------|-------------|
| **LaDe** | [Hugging Face - Cainiao-AI/LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) | Real-world logistics delivery dataset. |
| **Amazon Delivery Dataset** | [Kaggle](https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset) | Delivery time and shipment delay data from Amazon. |

---

## 🌦️ External API Used

**Historical Weather Data:**  
[Open-Meteo API](https://open-meteo.com/en/docs/historical-weather-api)  
Used to enrich dataset features with historical weather metrics.

---

## ☁️ Weather Labeling Rules

### 1. Fog
| Variable | Threshold |
|-----------|------------|
| Relative Humidity (2m) | > 90% |
| Cloud Cover Low | > 80% |
| Wind Speed (10m) | < 2 m/s |

---

### 2. Stormy
| Variable | Threshold |
|-----------|------------|
| Wind Gusts / Speed | > 12 m/s |
| Precipitation | > 2 mm/h |

---

### 3. Cloudy
| Variable | Threshold |
|-----------|------------|
| Cloud Cover | > 70% |
| Precipitation | < 1 mm/h |

---

### 4. Sandstorms
| Variable | Threshold |
|-----------|------------|
| Wind Speed | > 8–10 m/s |
| Precipitation | < 0.1 mm/h |
| Relative Humidity | < 40% |

---

### 5. Windy
| Variable | Threshold |
|-----------|------------|
| Wind Speed | 6–12 m/s |
| Precipitation | < 1 mm/h |

---

### 6. Sunny
| Variable | Threshold |
|-----------|------------|
| Cloud Cover | < 30% |
| Shortwave Radiation | High |
| Is Day | True |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/NexusDrive.git
cd NexusDrive
```

### 2. Create Virtual Environment (optional)

```bash
python -m venv venv
source venv/bin/activate  # for Linux/Mac
venv\Scripts\activate     # for Windows
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

---

## 🧪 Testing

### Run All Tests

```bash
pytest -v
```

### Test Only the Inference Pipeline

```bash
python -m tests.inference_pipeline
```

---

## 🚀 Running the Application

### Run the FastAPI Server (Local)

```bash
uvicorn main:app --reload
```

### Run MLflow for Experiment Tracking

```bash
mlflow server --host 127.0.0.1 --port 8080
```

---

## 🐳 Docker Deployment

### 1. Build Docker Image

```bash
docker build -t nexusdrive_fastapi .
```

### 2. Run with Docker Compose

```bash
docker-compose up --build
```

### 3. Verify Running Containers

```bash
docker ps
```

Expected:

```
CONTAINER ID   IMAGE                COMMAND                  STATUS          PORTS
2e17d678e179   nexusdrive_fastapi   "uvicorn main:app --…"   Up 8 minutes    0.0.0.0:8000->8000/tcp
92aff2e9a8ab   redis:7              "docker-entrypoint.s…"   Up 11 minutes   0.0.0.0:6379->6379/tcp
```

### 4. Access the API

```bash
http://localhost:8000/docs
```

---

## ☁️ Docker Hub Image

You can directly pull the image:

```bash
docker pull hamzakhan03/nexusdrive_fastapi:latest
```

Run it:

```bash
docker run -d -p 8000:8000 hamzakhan03/nexusdrive_fastapi:latest
```

---

## 🧰 Tech Stack

| Component               | Technology                      |
| ----------------------- | ------------------------------- |
| **Backend API**         | FastAPI                         |
| **Model Serving**       | Pickle + Scikit-learn pipelines |
| **Caching Layer**       | Redis                           |
| **Containerization**    | Docker, Docker Compose          |
| **Experiment Tracking** | MLflow                          |
| **Testing**             | Pytest                          |
| **Dataset Handling**    | Pandas, NumPy                   |
| **Logging**             | Python logging module           |

---

## 📂 Project Structure

```
NexusDrive/
│
├── main.py                     # FastAPI entrypoint
├── train_model.py              # Model training script
├── inference_pipeline.py       # Inference class
├── tests/
│   ├── inference_pipeline.py   # Unit tests
│   └── ...
├── models/
│   ├── best_regression_pipeline.pkl
│   ├── best_classification_pipeline.pkl
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Model serving

This model inference API provides FastAPI model serving at `/predict`. Pydantic validates requests, Redis caches repeated predictions, and Docker Compose allows containerized model serving for local testing. Training and evaluation are separate from serving and use MLflow for experiment tracking. This is not a managed production endpoint.

## 🧾 Example Endpoints

| Method | Endpoint          | Description                      |
| ------ | ----------------- | -------------------------------- |
| `POST` | `/predict` | Returns ETA and delay risk in one response |
| `GET`  | `/health`         | Reports basic server health        |

---

## 🧠 Model Lifecycle

1. Data preprocessing → feature engineering (time, location, weather)
2. Training using regression/classification pipelines
3. Model evaluation & tracking with MLflow
4. Pickle-based model export → `/models`
5. Loaded by FastAPI inference service
6. Caching frequent requests via Redis

---

## 🧮 Example Commands Summary

| Task                   | Command                                             |
| ---------------------- | --------------------------------------------------- |
| Train model            | `python train_model.py`                             |
| Run FastAPI            | `uvicorn main:app --reload`                         |
| Run MLflow             | `mlflow server --host 127.0.0.1 --port 8080`        |
| Run Tests              | `pytest -v`                                         |
| Run via Docker Compose | `docker-compose up --build`                         |
| Pull from Docker Hub   | `docker pull hamzakhan03/nexusdrive_fastapi:latest` |

---

## 👨‍💻 Author

**Hamza Khan**  
AI Engineer & Full-Stack Developer  
📧 [Contact](mailto:hamzakhan102003@gmail.com) | 🌐 [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/)

---

**⭐ Star this repository if you find it helpful!**
