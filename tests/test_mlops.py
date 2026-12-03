"""MLOps layer (src/mlops, scripts/mlops.py, the API's production endpoints) on quickly trained synthetic models."""

import importlib.util

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("lightgbm", exc_type=ImportError)
pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

import src.api.app as api  # noqa: E402
from src.config import PROJECT_ROOT, load_config  # noqa: E402
from src.mlops import lifecycle, monitor  # noqa: E402
from src.mlops.prediction_log import PredictionLog, load_predictions, log_dir  # noqa: E402
from src.mlops.registry import Registry  # noqa: E402
from tests.test_serving import trained  # noqa: E402,F401  (module-scoped fixture: synthetic data + models)


def _cli():
    spec = importlib.util.spec_from_file_location("mlops_cli", PROJECT_ROOT / "scripts" / "mlops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg_args(cfg):
    keys = ("interim_dir", "processed_dir", "tables_dir", "runs_dir", "figures_dir", "all_runs_csv")
    out = ["--mode", "synthetic"]
    for k in keys:
        out += ["--set", f"paths.{k}={cfg['paths'][k]}"]
    return out + ["--set", "evaluation.bootstrap.n_resamples=50"]


def _events(k: int, cart: bool = True):
    return [{"event_time": f"2019-10-28T14:00:{10 * i:02d}Z", "event_type": "cart" if cart and i == 1 else "view",
             "product_id": 1 + i % 2, "category_code": "electronics.smartphone", "brand": "apple",
             "price": 400.0 + i} for i in range(k)]


# --------------------------------------------------------------------------- pure parts
def test_registry_versions_promotion_and_rollback(tmp_path):
    cfg = load_config(overrides=[f"paths.tables_dir={tmp_path / 'tables'}", "data.mode=synthetic"])
    reg = Registry(cfg)
    assert reg.champion(5) is None and reg.ks() == []
    v1 = reg.register(5, "gru", "run-a", {"pr_auc": 0.3}, stage="champion", reason="initial")
    v2 = reg.register(5, "lightgbm", "run-b", {"pr_auc": 0.31})
    assert reg.champion(5)["run_id"] == "run-a" and v2["stage"] == "challenger"
    reg.promote(5, v2["version"], "better")
    stages = {v["version"]: v["stage"] for v in reg.versions(5)}
    assert reg.champion(5)["model"] == "lightgbm" and stages == {1: "archived", 2: "champion"}
    reg.promote(5, v1["version"], "rollback")
    assert reg.champion(5)["version"] == 1 and reg.ks() == [5]
    with pytest.raises(KeyError):
        reg.promote(5, 9)


def test_profile_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = monitor.numeric_profile(rng.normal(100, 20, 20_000))
    assert monitor.profile_psi(ref, rng.normal(100, 20, 5_000)) < 0.02
    assert monitor.profile_psi(ref, rng.normal(160, 20, 5_000)) > 0.25
    cat = monitor.categorical_profile(["a"] * 70 + ["b"] * 30)
    assert monitor.profile_psi(cat, ["a"] * 70 + ["b"] * 30) == pytest.approx(0, abs=1e-9)
    assert monitor.profile_psi(cat, ["b"] * 60 + ["c"] * 40) > 0.25
    const = monitor.numeric_profile(np.ones(100))
    assert const["kind"] == "constant" and monitor.profile_psi(const, np.ones(50)) < 0.01


def test_prediction_log_joins_feedback(tmp_path):
    log = PredictionLog(tmp_path)
    for i in range(3):
        log.prediction({"request_id": f"r{i}", "k": 5, "model": "m", "run_id": "x", "score": i / 3, "buyer": i == 2,
                        "latency_ms": 1.0, "features": {"price_mean": 10.0 * i, "main_category": "electronics"}})
    log.feedback("r2", True)
    log.feedback("r0", False)
    df = load_predictions(tmp_path, days=1, k=5)
    assert df.height == 3 and {"f_price_mean", "f_main_category"} <= set(df.columns)
    got = dict(zip(df["request_id"], df["purchased"]))
    assert got == {"r0": False, "r1": None, "r2": True}


# --------------------------------------------------------------------------- lifecycle on synthetic models
@pytest.fixture(scope="module")
def registered(trained):  # noqa: F811
    done = lifecycle.register_initial(trained)
    assert {v["k"] for v in done} >= {5}
    return trained


def test_register_initial_saves_champion_and_reference(registered):
    champ = Registry(registered).champion(5)
    assert champ["stage"] == "champion" and champ["version"] == 1 and champ["pr_auc"] is not None
    ref = monitor.load_reference(registered, 5)
    assert ref["run_id"] == champ["run_id"] and "price_mean" in ref["features"] and ref["n_scores"] > 0
    assert lifecycle.register_initial(registered) == []              # idempotent


@pytest.fixture()
def client(registered):
    original = api.config
    api.config = lambda: registered
    api.reload()
    yield TestClient(api.app)
    api.config = original
    api.reload()


def test_api_serves_champion_logs_and_takes_feedback(client, registered, monkeypatch):
    champ = Registry(registered).champion(5)
    r = client.post("/score", json={"k": 5, "events": _events(5)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == champ["model"] and body["model_version"] == champ["version"] and body["request_id"]
    assert client.post("/feedback", json={"request_id": body["request_id"], "purchased": True}).json()["stored"]
    df = load_predictions(log_dir(registered), days=1, k=5)
    row = df.filter(pl.col("request_id") == body["request_id"]).row(0, named=True)
    assert row["purchased"] is True and row["f_cart_count"] == 1
    assert client.get("/health").json()["champions"]["5"]["version"] == champ["version"]
    picked = client.post("/score", json={"k": 5, "model": "rule_based", "events": _events(5)}).json()
    assert picked["model"] == "rule_based" and "model_version" not in picked
    metrics = client.get("/metrics").text
    assert "pie_scores_total" in metrics and "pie_request_seconds_bucket" in metrics and "pie_model_info" in metrics


def test_api_batch_and_auth(client, monkeypatch):
    visits = [{"visit_id": "a", "events": _events(5)}, {"visit_id": "b", "events": _events(2)}]
    out = client.post("/score/batch", json={"k": 5, "visits": visits}).json()
    assert out[0]["visit_id"] == "a" and out[0]["result"]["score"] >= 0
    assert out[1]["visit_id"] == "b" and "K=5" in out[1]["error"]
    monkeypatch.setenv("PIE_API_KEYS", "s3cret,other")
    assert client.post("/score", json={"k": 5, "events": _events(5)}).status_code == 401
    assert client.post("/score", json={"k": 5, "events": _events(5)}, headers={"X-API-Key": "other"}).status_code == 200
    assert client.get("/health").status_code == 200 and client.get("/metrics").status_code == 200


def test_monitor_flags_price_shift(registered, tmp_path, monkeypatch):
    import shutil

    from src.mlops.settings import mlops_dir

    src_dir = mlops_dir(registered)                                  # copy registry + reference to a clean folder
    monkeypatch.setenv("PIE_MLOPS_DIR", str(tmp_path))
    shutil.copytree(src_dir / "reference", tmp_path / "reference")
    shutil.copy(src_dir / "registry_synthetic.json", tmp_path)
    ref = monitor.load_reference(registered, 5)
    log = PredictionLog(log_dir(registered))
    rng = np.random.default_rng(0)
    top = max(ref["features"]["price_mean"]["cuts"])
    for i in range(250):
        log.prediction({"request_id": f"r{i}", "k": 5, "model": "x", "run_id": ref["run_id"], "score": float(rng.random()),
                        "buyer": False, "latency_ms": 2.0, "features": {"price_mean": top * 3 + i}})
    rep = monitor.check(registered, 5)
    assert rep["status"] == "alert" and rep["drift_judged"] and rep["requests"] == 250
    assert any(a["kind"] == "drift" and "price_mean" in a["message"] for a in rep["alerts"])
    assert (tmp_path / "alerts.jsonl").exists() and monitor.latest_report(registered, 5)["status"] == "alert"


def test_retrain_decides_and_rollback(registered):
    study_runs = (registered["paths"]["all_runs_csv"])
    before = open(study_runs).read()
    d = lifecycle.retrain(registered, 5, "lightgbm", n_resamples=50, reason="test")
    assert open(study_runs).read() == before                          # the study's run table is untouched
    from src.mlops.settings import mlops_dir

    assert d["run_id"] in open(mlops_dir(registered) / "challenger_runs.csv").read()
    versions = {v["version"]: v for v in Registry(registered).versions(5)}
    new = versions[d["challenger"]]
    assert new["experiment"] == "mlops_challenger" and new["stage"] in ("champion", "rejected", "challenger")
    assert new["stage"] == ("champion" if d["promoted"] else "rejected")
    assert d["n"] > 0 and np.isfinite(d["gain"])
    if d["promoted"]:
        back = lifecycle.rollback(registered, 5)
        assert back["version"] == d["champion_before"]
    with pytest.raises(ValueError):
        lifecycle.train_challenger(registered, 5, "gru")


def test_cli_status_simulate_monitor(registered, capsys):
    cli, args = _cli(), _cfg_args(registered)
    original = api.config
    try:
        assert cli.main(["status", *args]) == 0
        assert "champion" in capsys.readouterr().out
        assert cli.main(["simulate", *args, "--k", "5", "--n", "40"]) == 0
        assert "Scored" in capsys.readouterr().out
        assert cli.main(["monitor", *args, "--k", "5"]) in (0, cli.ALERT_EXIT)
        assert "K=5" in capsys.readouterr().out
    finally:
        api.config = original
        api.reload()


def test_mlflow_mirror(registered, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    from src.mlops import tracking

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    champ = Registry(registered).champion(5)
    r = tracking.sync(registered, ["rq1_models"])
    assert r["mirrored"] == r["runs"] > 0
    assert tracking.sync(registered, ["rq1_models"])["mirrored"] == r["runs"]          # no duplicates
    mv = tracking.mirror_version(registered, 5, champ)
    mlc = tracking.client(registered)
    alias = mlc.get_model_version_by_alias("purchase-intent-k5", "champion")
    assert str(alias.version) == mv and alias.tags["pie.run_id"] == champ["run_id"]
    run = tracking.find_run(registered, champ["run_id"], mlc)
    assert "test_pr_auc" in run.data.metrics and run.data.tags["pie.model"] == champ["model"]
    assert len(mlc.search_runs([run.info.experiment_id])) == r["runs"]


def test_dashboard_mlops_page_with_traffic(registered, monkeypatch):
    """The MLOps page with a registered champion, logged traffic and feedback."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import src.config as config

    log = PredictionLog(log_dir(registered))
    for i in range(30):
        log.prediction({"request_id": f"d{i}", "k": 5, "model": "gru", "run_id": "x", "score": i / 30,
                        "buyer": i > 25, "latency_ms": 3.0, "features": {"price_mean": 100.0 + i}})
        log.feedback(f"d{i}", i % 3 == 0)
    monkeypatch.setenv("PYTHONPATH", str(PROJECT_ROOT))
    real = config.load_config
    over = [f"paths.{p}={registered['paths'][p]}" for p in
            ("interim_dir", "processed_dir", "tables_dir", "runs_dir", "figures_dir", "all_runs_csv")]
    monkeypatch.setattr(config, "load_config", lambda overrides=None, **kw: real(overrides=[*over, *(overrides or [])], **kw))
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "main.py"), default_timeout=120)
    at.session_state["mode"] = "synthetic"
    at.run()
    at.switch_page("views/mlops.py").run()
    assert not at.exception, at.exception
    assert any("Serving now" in m.label for m in at.metric)
    assert at.dataframe                                           # the registry table
