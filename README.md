# MLOps Deployment Pipeline

Train a scikit-learn model with MLflow tracking, register it in the MLflow
model registry, serve it with FastAPI and monitor feature drift. Docker and
Kubernetes manifests are included for deployment.

## Layout

| Path | Purpose |
|---|---|
| `src/training/train.py` | `ModelTrainer`: training, grid search, evaluation, model registration |
| `src/serving/server.py` | FastAPI app with `/health`, `/predict`, `/batch_predict`, `/model_info` |
| `src/monitoring/monitor.py` | Drift scores and metric history for deployed models |
| `docker/Dockerfile` | Container image for the serving API |
| `kubernetes/deployment.yaml` | Deployment + LoadBalancer service |

## Usage

```bash
pip install -r requirements.txt

# Train on synthetic data and print the test accuracy
python -m src.training.train

# Train and register "ProductionModel" (use data_path for your own CSV)
python -c "from src.training.train import train_production_model; train_production_model()"

# Serve the latest registered version (set MODEL_VERSION to pin one)
uvicorn src.serving.server:app --port 8000

# Build and deploy
docker build -f docker/Dockerfile -t ml-pipeline:latest .
kubectl apply -f kubernetes/deployment.yaml
```

Set `MLFLOW_TRACKING_URI` to point training and serving at the same MLflow
server; without it MLflow uses a local `mlruns` store.

## Tests

```bash
pytest tests/ -q
```

## License

MIT
