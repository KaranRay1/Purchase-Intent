"""Live store (src/live): catalogue, visit tracker, replay and the website, on synthetic models."""

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from src.live.catalog import Catalogue, category_label, product_name
from src.live.replay import Replayer
from src.live.tracker import VisitTracker


# --------------------------------------------------------------------------- catalogue
def _pm():
    rows = []
    for month, price in (("2020-03", 100.0), ("2020-04", 120.0)):
        rows += [
            {"month": month, "product_id": 1, "brand": "samsung", "price": price, "views": 50, "carts": 5, "purchases": 2,
             "sessions": 40, "revenue": 0.0, "category_code": "electronics.smartphone", "department": "electronics"},
            {"month": month, "product_id": 2, "brand": "apple", "price": 900.0, "views": 80, "carts": 9, "purchases": 4,
             "sessions": 60, "revenue": 0.0, "category_code": "electronics.smartphone", "department": "electronics"},
            {"month": month, "product_id": 3, "brand": "unknown", "price": 30.0, "views": 5, "carts": 0, "purchases": 0,
             "sessions": 5, "revenue": 0.0, "category_code": "furniture.living_room.sofa", "department": "furniture"},
            {"month": month, "product_id": 4, "brand": "x", "price": 10.0, "views": 99, "carts": 0, "purchases": 0,
             "sessions": 5, "revenue": 0.0, "category_code": "unknown", "department": "unknown"},
            {"month": month, "product_id": 5, "brand": "lg", "price": 50.0, "views": 1, "carts": 0, "purchases": 0,
             "sessions": 1, "revenue": 0.0, "category_code": "appliances.kitchen.kettle", "department": "appliances"},
        ]
    return pl.DataFrame(rows)


def test_names_and_labels():
    assert category_label("appliances.kitchen.refrigerators") == "Refrigerators"
    assert category_label("electronics.video.tv") == "TV"
    assert product_name("lg", "electronics.video.tv") == "LG TV"
    assert product_name("unknown", "furniture.living_room.sofa") == "Sofa"


def test_catalogue_queries():
    c = Catalogue(_pm(), min_views=3)
    assert len(c) == 3                                       # unknown category and rarely viewed products are left out
    assert c.get(1)["price"] == 120.0 and c.get(1)["name"] == "Samsung Smartphone"   # latest month's price
    assert [d["key"] for d in c.departments()] == ["electronics", "furniture"]
    assert c.search(q="apple").total == 1 and c.search(q="smartphone").total == 2
    assert [p["product_id"] for p in c.search(sort="price_asc").items] == [3, 1, 2]
    assert c.search(department="electronics", brand="apple").items[0]["product_id"] == 2
    assert [p["product_id"] for p in c.similar(1)] == [2]
    assert c.brands("electronics") == ["apple", "samsung"]
    assert {p["category_code"] for p in c.showcase()} == {"electronics.smartphone", "furniture.living_room.sofa"}
    page = c.search(per_page=2, page=2)
    assert page.total == 3 and page.pages == 2 and len(page.items) == 1


# --------------------------------------------------------------------------- tracker
PRODUCT = {"product_id": 7, "category_code": "electronics.smartphone", "brand": "apple", "price": 500.0}


class FakeEngine:
    def __init__(self):
        self.calls, self.feedback = [], []

    def score(self, k, events, source):
        self.calls.append((k, len(events), source))
        carts = sum(e["event_type"] == "cart" for e in events)
        return {"request_id": f"r{k}", "k": k, "intent": "high" if carts else "browsing", "buyer": bool(carts),
                "probability": 0.5 if carts else 0.05, "score": 0.5, "latency_ms": 1.0}

    def fb(self, rid, purchased):
        self.feedback.append((rid, purchased))


def test_tracker_scores_at_each_k_and_reports_purchase():
    e = FakeEngine()
    t = VisitTracker(e.score, e.fb, ks=(3, 5, 10))
    for i in range(5):
        s = t.click("v1", "cart" if i == 3 else "view", PRODUCT)
    assert [c[:2] for c in e.calls] == [(3, 3), (5, 5)]
    assert s["clicks"] == 5 and s["score"]["k"] == 5 and s["score"]["intent"] == "high" and s["next_k"] == 10
    assert s["cart"][0]["qty"] == 1 and s["cart_value"] == 500.0
    t.purchase("v1")
    assert sorted(e.feedback) == [("r3", True), ("r5", True)] and t.get("v1") is None
    st = t.stats()
    assert st["sources"]["web"]["purchases"] == 1 and st["conversion_by_intent"][0] == {
        "intent": "high", "visits": 1, "bought": 1, "rate": 1.0}
    assert [x["kind"] for x in t.since(0)] == ["scored", "scored", "purchase"]


def test_tracker_ends_idle_visits_as_no_purchase():
    e = FakeEngine()
    t = VisitTracker(e.score, e.fb, ks=(3,), timeout_sec=10)
    for _ in range(4):
        t.click("v2", "view", PRODUCT)
    t.click("v3", "view", PRODUCT)
    t.visits["v2"].last_seen -= 60
    assert t.sweep() == 1 and e.feedback == [("r3", False)] and "v3" in t.visits
    assert t.stats()["conversion_by_intent"][2]["visits"] == 1          # browsing, not bought
    with pytest.raises(ValueError):
        t.click("v3", "purchase", PRODUCT)


def test_tracker_limits():
    e = FakeEngine()
    t = VisitTracker(e.score, e.fb, ks=(3,), max_events=4, max_visits=2)
    for _ in range(9):
        t.click("a", "view", PRODUCT)
    assert t.get("a").events.__len__() == 4
    t.click("b", "view", PRODUCT)
    t.click("c", "view", PRODUCT)                            # third visit: the oldest one is ended
    assert len(t.visits) == 2 and "a" not in t.visits


# --------------------------------------------------------------------------- replay
def _sessions():
    t0 = datetime(2020, 4, 7, 14, 0, tzinfo=timezone.utc)                      # a Tuesday, 14:00
    rows = []
    for s, types in (("buyer-session", ["view", "view", "cart", "view", "purchase", "view"]),
                     ("looker-session", ["view", "view", "view", "view"])):
        for i, et in enumerate(types):
            rows.append({"user_session": s, "event_time": t0 + timedelta(seconds=30 * i), "event_type": et,
                         "product_id": 1, "category_id": 0, "category_code": "electronics.smartphone",
                         "brand": "apple", "price": 100.0})
    return pl.DataFrame(rows)


def test_replay_keeps_real_timing_and_outcomes():
    e = FakeEngine()
    t = VisitTracker(e.score, e.fb, ks=(3,))
    wall = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    r = Replayer(_sessions(), t, sessions_per_minute=6, speed=10, max_gap_sec=2, wall_start=wall)
    delivered = sum(r.tick(now) for now in [i * 0.5 for i in range(40)])
    assert delivered == 5 + 4                                  # the click after the purchase is dropped
    assert r.status()["started"] >= 2 and e.calls[0][2] == "replay"
    assert ("r3", True) in e.feedback and ("r3", False) in e.feedback
    st = t.stats()["sources"]["replay"]
    assert st["purchases"] >= 1 and st["scored"] >= 2


def test_replay_model_times_keep_weekday_hour_and_gaps():
    seen = []

    def score(k, events, source):
        seen.append([datetime.fromisoformat(x["event_time"]) for x in events])
        return None

    t = VisitTracker(score, ks=(3,))
    wall = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    r = Replayer(_sessions().filter(pl.col("user_session") == "looker-session"), t, 60, 10, 2, wall_start=wall)
    for i in range(20):
        r.tick(i * 0.5)
    times = seen[0]
    assert times[0].weekday() == 1 and times[0].hour == 14 and times[0] <= wall
    assert [(b - a).total_seconds() for a, b in zip(times, times[1:])] == [30, 30]


# --------------------------------------------------------------------------- website on synthetic models
pytest.importorskip("fastapi")
pytest.importorskip("lightgbm", exc_type=ImportError)
pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

import src.api.app as api  # noqa: E402
from src.mlops.prediction_log import load_predictions, log_dir  # noqa: E402
from tests.test_serving import trained  # noqa: E402,F401


@pytest.fixture(scope="module")
def site(trained):  # noqa: F811
    original = api.config
    api.config = lambda: trained
    api.reload()
    api.live.cache_clear()
    yield TestClient(api.app)
    api.config = original
    api.reload()
    api.live.cache_clear()


def test_store_pages_render(site):
    home = site.get("/")
    assert home.status_code == 200 and "Purchase Intent" in home.text and "pie_visit" in home.headers["set-cookie"]
    cat = api.live().catalogue
    p = cat.popular(1)[0]
    assert site.get(f"/p/{p['product_id']}").status_code == 200
    assert site.get(f"/c/{p['department']}").status_code == 200
    assert site.get("/search", params={"q": p["brand"]}).status_code == 200
    assert site.get("/live").status_code == 200 and site.get("/cart").status_code == 200
    assert site.get("/p/999999999").status_code == 404 and site.get("/c/nope").status_code == 404


def test_store_visit_is_scored_and_order_is_fed_back(site, trained):  # noqa: F811
    cat = api.live().catalogue
    items = cat.popular(6)
    ks = api.live().tracker.ks
    out = None
    for i in range(max(ks)):
        out = site.post("/api/events", json={"type": "cart" if i % 3 == 2 else "view",
                                             "product_id": items[i % len(items)]["product_id"]}).json()
    assert out["clicks"] == max(ks) and out["score"]["k"] == max(ks) and out["score"]["request_id"]
    assert site.get("/api/visit").json()["clicks"] == max(ks)
    order = site.post("/api/checkout").json()
    assert site.get(f"/order/{order['order_id']}").status_code == 200
    assert site.post("/api/checkout").status_code == 400                    # new visit: empty basket
    log = load_predictions(log_dir(trained), days=1)
    mine = log.filter(pl.col("request_id") == out["score"]["request_id"])
    assert mine["source"][0] == "web" and mine["purchased"][0] is True
    st = site.get("/live/stats").json()
    assert st["sources"]["web"]["purchases"] >= 1 and st["sources"]["web"]["scored"] >= len(ks)
    assert site.post("/api/events", json={"type": "purchase", "product_id": items[0]["product_id"]}).status_code == 422
