# MLOps: running the Purchase Intent Engine in production

This layer takes the study's trained models into a service that is tracked, monitored and
retrained. It lives in `src/mlops/` and `scripts/mlops.py`. The research scripts (01–25) never
import it, so the coursework results are unchanged by it. Settings are the `mlops:` section of
`config/config.yaml`.

```
 shop ──visit──▶ API /score ──▶ champion model (registry) ──▶ score, intent, action
   │                 │
   │                 ├─▶ prediction log (features, score, version)      ─┐
   └──outcome──▶ API /feedback ─▶ feedback log                          ├─▶ monitor: PSI drift + live PR-AUC
                     └─▶ /metrics ─▶ Prometheus ─▶ Grafana               │        │ alert (exit 3)
                                                                         │        ▼
   MLflow ◀── runs, metrics, model versions ◀── registry ◀── promote ◀── retrain: challenger vs champion
```

## Pieces

| Piece | Where | What it does |
|---|---|---|
| Model registry | `src/mlops/registry.py` → `results/mlops/registry_<mode>.json` | Versions per K with stages `champion`, `challenger`, `rejected`, `archived`; the API serves the champion. Rollback = promote an older version. |
| Experiment tracking | `src/mlops/tracking.py` | Mirrors every run folder (`results/runs/…`) into MLflow: tags, parameters, metrics, files. Registered model `purchase-intent-k<K>` per K, alias `champion`. |
| Prediction log | `src/mlops/prediction_log.py` → `results/mlops/prediction_log/<mode>/` | One JSON line per scored visit (request id, model version, score, latency, the 18 features) and per reported outcome. |
| Monitoring | `src/mlops/monitor.py` | PSI of each input and of the score against the champion's training reference (`results/mlops/reference/`); live PR-AUC with a bootstrap CI from the feedback; latency and buyer share. |
| Retraining | `src/mlops/lifecycle.py` | Trains a challenger on newer weeks, compares it with the champion on the same test visits (paired bootstrap), promotes only if it is not worse. |
| Metrics | `src/mlops/metrics.py` → `GET /metrics` | Prometheus counters and histograms: requests, latency, scores, buyer decisions, serving version, feedback. |
| Deployment | `docker-compose.yml`, `deploy/` | API, dashboard, MLflow server, Prometheus (with alert rules), Grafana dashboard, hourly monitor. |
| CI/CD | `.github/workflows/ci.yml` | Lint, tests, image build and compose check on every push; on `main` the image is pushed to `ghcr.io`. |

## The loop

**1. Register.** `python scripts/mlops.py register` makes the study's recommended model the
version-1 champion for each K. That is the fastest model statistically tied with the most
accurate one (the rule the dashboard uses). It also saves the drift reference: the training
distribution of every feature (10 quantile bins or category shares) and the champion's scores.
Add `--mlflow` to create the MLflow model versions as well. Current champions on the full data:
GRU at K = 3 and K = 5, logistic regression at K = 10.

**2. Serve.** `uvicorn src.api.app:app --port 8000`. `/score` without a `model` uses the
champion and returns `model_version` and a `request_id`. Each call is logged. The shop later
sends `POST /feedback {"request_id": …, "purchased": true}`. `/score/batch` takes up to 1,000
visits. With `PIE_API_KEYS=key1,key2` every endpoint except `/health` and `/metrics` needs
`X-API-Key`.

**3. Monitor.** `python scripts/mlops.py monitor` checks the last `window_days` (7) for each
registered K:

- *drift*: PSI per input and for the score. Below 0.10 is stable, 0.10–0.25 a warning, above 0.25
  an alert. Drift is judged only once at least `min_requests` (200) visits are logged;
- *accuracy*: live PR-AUC on the visits with feedback, once at least `min_buyers` (30) buyers are
  known. It is an alert when the whole 95 % bootstrap CI lies more than `max_pr_auc_drop` (15 %)
  below the champion's test PR-AUC, and a warning when only the point estimate does. A few dozen
  buyers give a wide interval: on the full data, random 600-visit samples of the GRU's own test
  period range from PR-AUC 0.26 to 0.45, so a point estimate alone would raise false alarms.

The report goes to `results/mlops/monitor/` and alerts to `results/mlops/alerts.jsonl`. The exit
code is 3 on an alert, so cron, Airflow or a CI job can act on it. `--every 3600` loops, and
`--retrain-on-alert` chains step 4.

**4. Retrain.** `python scripts/mlops.py retrain --k 5` trains a challenger (default LightGBM)
on the training *and* validation weeks, using the newest 15 % of them for early stopping and the
threshold. It has therefore seen data up to the start of the test period, while the champion
stopped earlier. Both are scored on the same test visits. The challenger is promoted when its
PR-AUC gain is at least `min_gain` (0) and the 95 % CI lower bound of the gain is above
`-max_loss` (−0.005). Otherwise it is stored as `rejected`. Every decision is appended to
`results/mlops/retrain_log.jsonl`.

On the full data (K = 5), the LightGBM challenger reached PR-AUC 0.3328 against the GRU
champion's 0.3352 on 295,645 test visits: a gain of −0.0024 [−0.0042, −0.0005]. It was rejected,
so the GRU kept serving.

**5. Reload / roll back.** `POST /admin/reload` makes a running API serve the new champion.
`python scripts/mlops.py rollback --k 5 [--version N]` re-promotes an earlier version.

## Trying it without a server

```bash
.venv/bin/python scripts/mlops.py register
.venv/bin/python scripts/mlops.py simulate --k 5 --n 500                     # real test-period visits + outcomes
.venv/bin/python scripts/mlops.py simulate --k 5 --n 300 --price-shift 2.5   # a price shock: drift
.venv/bin/python scripts/mlops.py monitor --k 5 --days 0.01
.venv/bin/python scripts/mlops.py status
```

`simulate` sends visits through the API in-process (or to `--url http://host:8000`). When the
processed data is not on the machine, it generates synthetic visits instead. The dashboard's
**Engine → MLOps** page shows the same report.

## MLflow

Local: runs and versions go to `results/mlops/mlflow.db` (SQLite) with artifacts in
`results/mlops/mlartifacts/`. Browse them with

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///results/mlops/mlflow.db
```

`python scripts/mlops.py sync` mirrors every completed run of the mode, about 300 for the full
study. Re-running it is safe because already-mirrored runs are skipped. With a server, set
`MLFLOW_TRACKING_URI=http://host:5000`; the compose stack sets it for the monitor service.

## Docker stack

```bash
docker compose --profile mlops up --build
```

| Service | Port | |
|---|---|---|
| api | 8000 | FastAPI, `/docs`, `/metrics` |
| dashboard | 8501 | Streamlit (includes the MLOps page) |
| mlflow | 5000 | tracking server + model registry (SQLite + local artifacts in a volume) |
| prometheus | 9090 | scrapes the API every 15 s; alert rules in `deploy/prometheus/alerts.yml` (API down, p95 latency > 100 ms, error rate > 2 %, buyer share far from 12 %) |
| grafana | 3000 | dashboard *Purchase Intent Engine*: traffic, latency, score distribution, buyer share, serving versions, feedback |
| monitor | – | `mlops.py monitor --every 3600 --mlflow` |

`results/` and `data/` are mounted, so the registry, logs and runs are shared with the host.
Register once before the first start (`python scripts/mlops.py register`). Without the step,
the API still serves the recommended study model.

## Scaling further

- **More traffic.** The API is stateless apart from the log files. Run several replicas behind a
  load balancer (`uvicorn --workers N`, or more containers); one CPU core scores about 200 visits
  a second at a p95 of about 6 ms with the GRU.
- **Prediction log at scale.** Replace the JSON-lines files with a queue or a warehouse table.
  Only `PredictionLog` and `load_predictions` touch the format.
- **Registry backend.** The registry JSON can be swapped for MLflow's registry as the source of
  truth. It is already mirrored there, with the alias `champion`.
- **Scheduling.** The monitor's exit code and `--retrain-on-alert` fit cron, Airflow or a
  scheduled GitHub Actions job.

## Files kept in git and files that are not

Kept: `results/mlops/registry_<mode>.json` and `results/mlops/reference/` (small JSON). These
let a fresh clone serve and monitor the shipped demo models.

Ignored: the prediction log, monitor reports, alerts, the retrain log and the MLflow store
(runtime state; see `.gitignore`).
