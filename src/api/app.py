"""REST API for the purchase-intent engine.

Run from the project root::

    uvicorn src.api.app:app --port 8000

Interactive docs at http://localhost:8000/docs. Settings come from environment variables:

* ``PIE_MODE``: which trained runs to serve (``full``, ``dev`` or ``synthetic``; default ``full``)
* ``PIE_CONFIG_OVERRIDES``: extra ``key=value`` config overrides, separated by ``;``
* ``PIE_API_KEYS``: comma-separated keys; when set, every endpoint except ``/health`` and
  ``/metrics`` needs the header ``X-API-Key``
* ``PIE_PREDICTION_LOG``: ``0`` turns the prediction log off (default: ``mlops.prediction_log``)

Endpoints:

* ``GET  /health``           liveness, mode, which K have trained models and the serving versions
* ``GET  /models?k=5``       models, thresholds, the recommended model and the registered champion
* ``POST /score``            score one visit (default: the registered champion, else the recommended model)
* ``POST /score/all``        score one visit with every study model
* ``POST /score/batch``      score up to 1,000 visits in one call
* ``POST /feedback``         report whether a scored visit ended in a purchase (live accuracy)
* ``GET  /metrics``          Prometheus metrics (traffic, latency, scores, serving version)
* ``POST /admin/reload``     reload config, models and the registry (after a promotion)

The same server also hosts the **live store** (``src/live``): the shop website at ``/``, the live
operations page at ``/live``, and the replay of REES46 test-period visits in the background
(``PIE_REPLAY=0`` turns the replay off, ``PIE_LIVE=0`` the whole store).

The study models are the primary-seed runs saved by ``scripts/03_run_experiments.py``; the
champion is whatever ``src.mlops.registry`` names (see ``scripts/mlops.py``). Scoring uses the
same feature code as training (``src.serving.predictor.SessionPredictor``). Every scored visit
is logged with its features (``src.mlops.prediction_log``) for drift monitoring.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import polars as pl
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import load_config
from src.mlops import metrics as prom
from src.mlops.monitor import feature_names
from src.mlops.prediction_log import PredictionLog, log_dir
from src.mlops.registry import Registry
from src.mlops.settings import settings
from src.serving.predictor import EVENT_COLUMNS, SessionPredictor, available_ks
from src.serving.recommend import intent, recommended
from src.serving.results import ResultStore, demo_overrides

VERSION = "1.1.0"
MAX_BATCH = 1000


# --------------------------------------------------------------------------- schemas
class Event(BaseModel):
    event_time: datetime = Field(description="ISO 8601; assumed UTC when no offset is given")
    event_type: Literal["view", "cart"] = Field(description="Purchases cannot be in the input")
    product_id: int
    category_id: int = 0
    category_code: str = "unknown"
    brand: str = "unknown"
    price: float = Field(gt=0)


class ScoreRequest(BaseModel):
    events: list[Event] = Field(min_length=1, description="The visit's clicks so far; the first K are used")
    k: int = Field(5, description="Clicks seen before scoring (a K with trained models)")
    model: str | None = Field(None, description="Study model name; default is the registered champion at K")
    explain: bool = Field(False, description="Add LightGBM per-feature contributions (log-odds)")

    model_config = {"json_schema_extra": {"examples": [{
        "k": 3,
        "events": [
            {"event_time": "2020-04-10T14:00:00Z", "event_type": "view", "product_id": 1005115,
             "category_code": "electronics.smartphone", "brand": "apple", "price": 900.9},
            {"event_time": "2020-04-10T14:00:40Z", "event_type": "view", "product_id": 1005115,
             "category_code": "electronics.smartphone", "brand": "apple", "price": 900.9},
            {"event_time": "2020-04-10T14:01:30Z", "event_type": "cart", "product_id": 1005115,
             "category_code": "electronics.smartphone", "brand": "apple", "price": 900.9},
        ],
    }]}}


class Score(BaseModel):
    model: str
    probability: float | None = Field(None, description="calibrated purchase probability (null if not calibrated)")
    score: float = Field(description="ranking score (class-balanced, not a probability)")
    threshold: float
    buyer: bool
    intent: Literal["high", "warm", "browsing"]
    action: str
    latency_ms: float
    run_id: str


class ScoreResponse(Score):
    k: int
    request_id: str | None = Field(None, description="send it back to /feedback once the visit's outcome is known")
    model_version: int | None = Field(None, description="registry version (null for a study model picked by name)")
    explanation: list[dict[str, Any]] | None = None


class Visit(BaseModel):
    visit_id: str | None = Field(None, description="your own id, echoed back")
    events: list[Event] = Field(min_length=1)


class BatchRequest(BaseModel):
    visits: list[Visit] = Field(min_length=1, max_length=MAX_BATCH)
    k: int = 5
    model: str | None = None


class BatchItem(BaseModel):
    visit_id: str | None = None
    result: ScoreResponse | None = None
    error: str | None = None


class Feedback(BaseModel):
    request_id: str
    purchased: bool


# --------------------------------------------------------------------------- state
def _cfg() -> dict[str, Any]:
    mode = os.environ.get("PIE_MODE", "full")
    extra = [o for o in os.environ.get("PIE_CONFIG_OVERRIDES", "").split(";") if o.strip()]
    cfg = load_config(overrides=[f"data.mode={mode}", *extra])
    demo = demo_overrides(cfg)                 # no trained runs on this machine: serve the demo bundle
    return load_config(overrides=[f"data.mode={mode}", *extra, *demo]) if demo else cfg


@lru_cache(maxsize=1)
def config() -> dict[str, Any]:
    return _cfg()


@lru_cache(maxsize=8)
def predictor(k: int) -> SessionPredictor:
    return SessionPredictor(config(), k)


@lru_cache(maxsize=8)
def champion(k: int) -> tuple[dict[str, Any], SessionPredictor] | None:
    """The registered champion for K and a predictor holding exactly its run (None if none registered)."""
    v = Registry(config()).champion(k)
    if v is None:
        return None
    try:
        p = SessionPredictor(config(), k, run_ids={v["model"]: v["run_id"]})
    except FileNotFoundError:
        return None                            # registered run not on this machine: fall back to the study models
    prom.model_info(k, v["model"], v["version"], v["run_id"])
    return v, p


@lru_cache(maxsize=1)
def prediction_log() -> PredictionLog | None:
    flag = os.environ.get("PIE_PREDICTION_LOG")
    on = settings(config())["prediction_log"] if flag is None else flag.lower() not in ("0", "off", "false", "no")
    return PredictionLog(log_dir(config())) if on else None


def reload() -> None:
    for f in (config, predictor, champion, prediction_log):
        getattr(f, "cache_clear", lambda: None)()          # config may be replaced (tests, simulator)


def recommended_model(k: int) -> str | None:
    store = ResultStore(config())
    rq1 = store.csv("rq1_model_comparison")
    if rq1 is None or not rq1.filter(pl.col("k") == k).height:
        return None
    ship, _ = recommended(rq1, store.csv("rq1_pairwise_tests"), store.csv("rq4_efficiency"), k)
    return ship


def require_key(x_api_key: str | None = Header(None, description="needed when the server sets PIE_API_KEYS")) -> None:
    keys = {k.strip() for k in os.environ.get("PIE_API_KEYS", "").split(",") if k.strip()}
    if keys and x_api_key not in keys:
        raise HTTPException(401, "Missing or invalid X-API-Key header.")


def _events_frame(events: list[Event]) -> pl.DataFrame:
    rows = [e.model_dump() for e in events]
    for r in rows:
        t = r["event_time"]
        r["event_time"] = t.replace(tzinfo=None) if t.tzinfo is None else t
    df = pl.DataFrame(rows)
    ts = df["event_time"]
    df = df.with_columns(event_time=(ts.dt.replace_time_zone("UTC") if ts.dtype.time_zone is None  # type: ignore[union-attr]
                                     else ts.dt.convert_time_zone("UTC")))
    return df.select([pl.col(c).cast(t) for c, t in EVENT_COLUMNS.items()])


def _check_k(k: int) -> SessionPredictor:
    ks = available_ks(config())
    if k not in ks:
        raise HTTPException(404, f"No trained models for K={k}; available: {ks}")
    return predictor(k)


def _to_score(s) -> Score:
    it = intent(s.score, s.threshold)
    prob = round(s.probability, 6) if s.probability is not None else None
    return Score(model=s.model, probability=prob, score=round(s.score, 6), threshold=round(s.threshold, 6), buyer=bool(s.decision),
                 intent=it.level, action=it.action, latency_ms=round(s.latency_ms, 3), run_id=s.run_id)


def _pick(k: int, model: str | None) -> tuple[SessionPredictor, str, int | None]:
    """Predictor, model name and registry version for a request."""
    p = _check_k(k)
    if model is None:
        champ = champion(k)
        if champ is not None:
            v, cp = champ
            return cp, v["model"], v["version"]
        model = recommended_model(k) or p.models[-1]
    if model not in p.loaded:
        raise HTTPException(404, f"Model {model!r} not available at K={k}; available: {p.models}")
    return p, model, None


def _log(p: SessionPredictor, events: pl.DataFrame, out: ScoreResponse, source: str = "api") -> None:
    prom.score(out.k, out.model, out.score, out.buyer)
    log = prediction_log()
    if log is None:
        return
    try:
        f = p.features(events).row(0, named=True)
        keep = set(feature_names(p.cfg))
        feats = {n: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for n, v in f.items() if n in keep}
    except Exception:                                   # logging must never fail a request
        feats = {}
    log.prediction({"request_id": out.request_id, "source": source, "k": out.k, "model": out.model, "run_id": out.run_id,
                    "model_version": out.model_version, "score": out.score, "probability": out.probability,
                    "buyer": out.buyer, "latency_ms": out.latency_ms, "features": feats})


def _score_one(k: int, model: str | None, events_in: list[Event], explain: bool = False,
               source: str = "api") -> ScoreResponse:
    p, name, version = _pick(k, model)
    if len(events_in) < k:
        raise HTTPException(422, f"Need at least K={k} events, got {len(events_in)}.")
    events = _events_frame(events_in)
    start = time.perf_counter()
    try:
        s = p.predict(events, models=[name])[0]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    out = ScoreResponse(k=k, request_id=uuid.uuid4().hex, model_version=version, **_to_score(s).model_dump())
    if explain:
        c = p.contributions(events)
        out.explanation = None if c is None else c.to_dicts()
    out.latency_ms = round((time.perf_counter() - start) * 1000, 3)
    _log(p, events, out, source)
    return out


# --------------------------------------------------------------------------- live store
def _live_score(k: int, events: list[dict[str, Any]], source: str) -> dict[str, Any] | None:
    """Score a live visit at K with the champion (None when no model serves this K)."""
    if k not in available_ks(config()):
        return None
    try:
        return _score_one(k, None, [Event(**e) for e in events], source=source).model_dump()
    except HTTPException:
        return None


def _live_feedback(request_id: str, purchased: bool) -> None:
    log = prediction_log()
    if log is not None:
        log.feedback(request_id, purchased)
        prom.feedback(purchased)


@lru_cache(maxsize=1)
def live():
    """The store: catalogue, visit tracker and replay for the served data mode."""
    from src.live.catalog import Catalogue
    from src.live.replay import Replayer
    from src.live.tracker import VisitTracker
    from src.live.web import LiveContext

    cfg = config()
    lc = cfg.get("live") or {}
    ks = tuple(k for k in lc.get("ks", (3, 5, 10)) if k in available_ks(cfg)) or tuple(available_ks(cfg))
    tracker = VisitTracker(_live_score, _live_feedback, ks=ks, timeout_sec=60 * float(lc.get("visit_timeout_min", 30)),
                           max_events=int(lc.get("max_events_per_visit", 200)))
    return LiveContext(cfg=cfg, catalogue=Catalogue.from_config(cfg), tracker=tracker,
                       replayer=Replayer.from_config(cfg, tracker),
                       dashboard_url=os.environ.get("PIE_DASHBOARD_URL", "http://localhost:8501"))


async def _sweep_forever(tracker, every: float = 30.0) -> None:
    while True:
        await asyncio.sleep(every)
        await asyncio.to_thread(tracker.sweep)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tasks: list[asyncio.Task] = []
    if os.environ.get("PIE_LIVE", "1") != "0":
        try:
            ctx = await asyncio.to_thread(live)
        except Exception as exc:                          # the API must start even without a store
            print(f"live store not started: {exc}")
            ctx = None
        if ctx is not None:
            tasks.append(asyncio.create_task(_sweep_forever(ctx.tracker)))
            if ctx.replayer is not None and os.environ.get("PIE_REPLAY", "1") != "0":
                tasks.append(asyncio.create_task(ctx.replayer.run()))
    yield
    for t in tasks:
        t.cancel()


# --------------------------------------------------------------------------- app
app = FastAPI(
    title="Purchase Intent Engine",
    version=VERSION,
    summary="Scores an online-shop visit from its first clicks: purchase probability, intent level and next action.",
    lifespan=lifespan,
)


@app.middleware("http")
async def _observe(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        prom.request(getattr(route, "path", "unmatched"), status, time.perf_counter() - start)


@app.get("/health")
def health() -> dict[str, Any]:
    cfg = config()
    reg = Registry(cfg)
    serving = {str(k): {"model": v["model"], "version": v["version"]}
               for k in reg.ks() if (v := reg.champion(k)) is not None}
    return {"status": "ok", "version": VERSION, "mode": cfg["data"]["mode"], "ks": available_ks(cfg),
            "champions": serving}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    body, ctype = prom.exposition()
    return Response(body, media_type=ctype)


@app.get("/models", dependencies=[Depends(require_key)])
def models(k: int = Query(5, description="Clicks seen before scoring")) -> dict[str, Any]:
    p = _check_k(k)
    return {
        "k": k,
        "recommended": recommended_model(k),
        "champion": Registry(config()).champion(k),
        "models": [{"model": lm.name, "threshold": float(lm.model.threshold), "run_id": lm.run_id}
                   for lm in p.loaded.values()],
    }


@app.post("/score", response_model=ScoreResponse, response_model_exclude_none=True,
          dependencies=[Depends(require_key)])
def score(req: ScoreRequest) -> ScoreResponse:
    return _score_one(req.k, req.model, req.events, req.explain)


@app.post("/score/all", response_model=list[Score], dependencies=[Depends(require_key)])
def score_all(req: ScoreRequest) -> list[Score]:
    p = _check_k(req.k)
    if len(req.events) < req.k:
        raise HTTPException(422, f"Need at least K={req.k} events, got {len(req.events)}.")
    try:
        return [_to_score(s) for s in p.predict(_events_frame(req.events))]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/score/batch", response_model=list[BatchItem], response_model_exclude_none=True,
          dependencies=[Depends(require_key)])
def score_batch(req: BatchRequest) -> list[BatchItem]:
    _pick(req.k, req.model)                       # fail fast on an unknown K or model
    out = []
    for v in req.visits:
        try:
            out.append(BatchItem(visit_id=v.visit_id, result=_score_one(req.k, req.model, v.events)))
        except HTTPException as exc:
            out.append(BatchItem(visit_id=v.visit_id, error=str(exc.detail)))
    return out


@app.post("/feedback", dependencies=[Depends(require_key)])
def feedback(fb: Feedback) -> dict[str, Any]:
    log = prediction_log()
    if log is None:
        raise HTTPException(409, "The prediction log is off (PIE_PREDICTION_LOG=0); feedback is not stored.")
    log.feedback(fb.request_id, fb.purchased)
    prom.feedback(fb.purchased)
    return {"stored": True}


@app.post("/admin/reload", dependencies=[Depends(require_key)])
def admin_reload() -> dict[str, Any]:
    reload()
    return health()


# --------------------------------------------------------------------------- website
from src.live.web import router as _store_router  # noqa: E402

app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parents[1] / "live" / "static")), name="static")
app.include_router(_store_router(lambda: live()))
