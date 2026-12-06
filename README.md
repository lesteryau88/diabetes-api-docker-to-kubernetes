# Diabetes Prediction API: From Notebook to Kubernetes

One model, four deployment stages: a diabetes classifier trained in a containerized notebook, served by a FastAPI container, extended with a PostgreSQL prediction log via Docker Compose, and finally deployed to Kubernetes with autoscaling.

TripleTen AI/ML Engineering program: Docker, Docker Compose and Kubernetes coursework.

```
01-training         02-docker-api        03-docker-compose          04-kubernetes
───────────         ─────────────        ─────────────────          ─────────────
Jupyter in    ──►   FastAPI in a   ──►   API + PostgreSQL     ──►   2–10 API pods (HPA)
Docker, trains      slim container       prediction logging         + Postgres, Secret,
the model                                                           LoadBalancer
```

## The model

Logistic regression on the Pima Indians Diabetes dataset (768 patients, 8 health measurements), with a stratified 80/20 split:

| Metric | Value |
|---|---|
| Accuracy | 0.714 |
| ROC AUC | 0.823 |
| Recall (diabetic) | 0.52 |

The model is deliberately simple; the focus of this repo is packaging and deployment. It misses about half of diabetic patients at the default 0.5 threshold, so a real screening tool would need a lower threshold or a stronger model. The API reports a probability and a Low/Medium/High risk level (below 0.3 / 0.3–0.7 / above 0.7) to support that.

## Stage 1: Training environment (`01-training/`)

A reproducible Jupyter environment (`jupyter/base-notebook`, Python 3.11, pinned libraries) so everyone on a team trains with identical package versions.

```bash
cd 01-training
docker build -t ml-diabetes-training .
docker run -p 8888:8888 -v "$(pwd):/home/jovyan/work" ml-diabetes-training
```

Open `notebooks/diabetes-model-training.ipynb`; it trains the model and saves `models/diabetes_logistic_model.joblib`.

## Stage 2: Model API in Docker (`02-docker-api/`)

FastAPI service on `python:3.11-slim`.

```bash
cd 02-docker-api
docker build -t diabetes-api .
docker run -p 8000:8000 diabetes-api
```

| Method | Path | Description |
|---|---|---|
| GET | `/` | Status and whether the model loaded |
| GET | `/health` | Returns 503 if the model failed to load |
| POST | `/predict` | Prediction for one patient |
| POST | `/predict-batch` | Predictions for a list of patients |
| GET | `/model-info` | Model type and feature names |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "number_of_times_pregnant": 2, "plasma_glucose_concentration": 120,
  "diastolic_blood_pressure": 70, "triceps_skin_fold_thickness": 25,
  "serum_insulin": 80, "body_mass_index": 25.5,
  "diabetes_pedigree_function": 0.5, "age_years": 30}'
# {"prediction":0,"probability":0.148,"risk_level":"Low"}
```

Interactive docs: http://localhost:8000/docs

## Stage 3: API + database with Docker Compose (`03-docker-compose/`)

Adds a PostgreSQL service. Every prediction is written to a `prediction_logs` table (input, prediction, probability, risk level, timestamp), which is the raw material for monitoring a model in production.

```bash
cd 03-docker-compose
cp .env.example .env        # set your own POSTGRES_PASSWORD
docker compose up --build
```

- The API waits for the database **health check** (`pg_isready`) before starting.
- `database/init.sql` creates the table on first start; data persists in a named volume.
- New endpoint: `GET /prediction-history?limit=10` returns recent predictions.
- `GET /` also reports `database_connected`.

If logging fails, the prediction is still returned; the failure is only printed to the logs.

## Stage 4: Kubernetes (`04-kubernetes/`)

| Manifest | What it does |
|---|---|
| `api-deployment.yaml` | 2 API replicas with CPU/memory requests and limits, readiness and liveness probes |
| `api-hpa.yaml` | Horizontal Pod Autoscaler: 2–10 replicas, targeting 50% CPU |
| `api-service.yaml` | LoadBalancer exposing port 8000 |
| `database-deployment.yaml` | PostgreSQL 15 |
| `database-init-configmap.yaml` | Creates the `prediction_logs` table on first start |
| `database-service.yaml` | ClusterIP so only the API can reach the database |

Run on a local cluster (Docker Desktop Kubernetes or minikube):

```bash
# 1. Build the API image (stage 3's API, with database logging)
docker build -t diabetes-api:local 03-docker-compose/api
#    minikube only: minikube image load diabetes-api:local

# 2. Store the database password as a Secret (never in the manifests)
kubectl create secret generic diabetes-db-credentials --from-literal=password='choose-a-password'

# 3. Deploy
kubectl apply -f 04-kubernetes/
kubectl get pods,svc,hpa
```

The HPA needs the Kubernetes **metrics-server** (`minikube addons enable metrics-server`). On minikube, run `minikube tunnel` to give the LoadBalancer an address.

## Design notes and limitations

- **No credentials in the repo.** The database password comes from a gitignored `.env` file (Compose) or a Kubernetes Secret.
- **One image, two orchestrators.** Stages 3 and 4 run the identical API image, so behavior is the same under Compose and Kubernetes.
- **The Kubernetes database is not persistent.** It uses an `emptyDir` volume, so logs are lost if the pod restarts. Production would use a PersistentVolumeClaim or a managed database (e.g. Amazon RDS).
- **Single-instance Postgres.** Fine for a demo; production would use a replicated or managed database.

## Next steps

- PersistentVolumeClaim for the database and an Ingress instead of a LoadBalancer
- Push images to a registry and deploy with a CI/CD pipeline
- Build a monitoring dashboard on top of `prediction_logs` (prediction rate, risk mix, input drift)
- Swap in a stronger model (e.g. gradient boosting) and tune the threshold for recall
