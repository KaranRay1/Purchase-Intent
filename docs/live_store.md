# The live store

The engine runs inside a working shop website. Every visit is scored as it happens, and the
shop reacts to the score. The website is served by the same FastAPI app as the REST API:

```bash
bash start.sh store            # or: .venv/bin/python -m uvicorn src.api.app:app --port 8000
```

| Page | URL |
|---|---|
| Storefront | <http://localhost:8000/> |
| Live operations | <http://localhost:8000/live> |
| API docs | <http://localhost:8000/docs> |

## Where the live data comes from

No public source streams real shoppers' clicks from an online shop. REES46 itself stops in April
2020. The store therefore gets its traffic two ways, and keeps them apart everywhere:

| Source | What it is | Marked as |
|---|---|---|
| **Web** | People using the website. Each product page view and each add-to-basket is a click, and an order is a purchase. | `web` |
| **Replay** | Real REES46 visits from the April 2020 test period, which the models never trained on, streamed back as background shoppers with their real outcomes. | `replay` |

The replayed visits come from `results/demo/<mode>/replay_sessions.parquet`, built by
`scripts/live_build_replay.py`. For the full data it holds 25,000 visits and 174,136 clicks; 9.5 %
of the visits end in a purchase. The file is 2.3 MB, so it ships with the project.

Products and prices are the 200,190 REES46 products with a known category and at least two views
(`src/live/catalog.py`). REES46 has no product names or pictures, so a product is named
"<Brand> <category>" and shown with a coloured tile.

## How a visit is scored

1. A visit is one browser until it has been idle for 30 minutes (`live.visit_timeout_min`), held
   in the cookie `pie_visit`. The cookie stores a random id and nothing personal.
2. Views and add-to-baskets are the model's input. When the visit reaches **3, 5 and 10 clicks**
   (`live.ks`), that K's registered champion scores it through the API's normal scoring path.
   That path computes the same features as in training, logs the score to the prediction log
   (with `source` = `web` or `replay`) and updates the Prometheus metrics.
3. The store reacts to the intent level:
   - **high**: a "ready when you are" checkout prompt, with no discount;
   - **warm**: a free-delivery nudge;
   - **browsing**: popular ideas instead of a coupon.

   The panel **What the model sees** shows the clicks, the probability, the intent, the model
   version and the latency.
4. When the visit orders, every score it received is reported back as `purchased = true`. When it
   ends without an order, its scores are reported as `false`. This feedback feeds the live PR-AUC
   in `scripts/mlops.py monitor` and on the dashboard's MLOps page.

As in the study, nothing after a purchase is scored, and a visit that buys before its K-th click
is not scored at that K.

## Replay timing

Replayed clicks are **delivered** six times faster than they happened, and never more than 20
seconds apart (`live.replay.speed`, `max_gap_sec`), so the store stays lively. New visits start
at 12 a minute (`sessions_per_minute`).

The **model** still sees each visit's real timing. Its event times are the original ones moved
forward by whole weeks, which keeps the weekday, the hour of day and every gap between clicks as
in the data. A replayed visit therefore gets the same score the model would have given it in
April 2020. The live accuracy measured on replayed visits is comparable with the test results.

## Live operations page

`/live` streams every scoring and every order (Server-Sent Events) and shows:

- active visits, scores and orders for each source;
- the share of scores flagged as likely buyers;
- **conversion by intent**: of the visits that have ended, the share that ordered, grouped by
  their last intent level. This is the live check that "high intent" visits really buy more.

## Settings

The settings are the `live:` section of `config/config.yaml`. These environment variables also
apply:

- `PIE_REPLAY=0`: no replay;
- `PIE_LIVE=0`: no store at all;
- `PIE_DASHBOARD_URL`: the link to the Streamlit dashboard.

## Running it for real

The visit state lives in memory in one process. To run several servers, move `VisitTracker`'s
dictionaries to Redis; the class is the only place that holds them. Put the API behind HTTPS,
and set `PIE_API_KEYS` so the scoring API is protected. The website's own endpoints stay public
because browsers call them.
