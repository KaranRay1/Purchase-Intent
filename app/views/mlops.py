"""MLOps: which model version serves, how live traffic looks, drift, alerts and retraining decisions."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import polars as pl
import streamlit as st

import ui
from src.mlops import monitor
from src.mlops.prediction_log import load_predictions, log_dir
from src.mlops.registry import Registry
from src.mlops.settings import mlops_dir, settings

cfg, K = ui.cfg(), ui.k()
ink, pal = ui.INK[ui.theme()], ui.SERIES[ui.theme()]
ui.page_header("MLOps", "The engine in production: the served model version, live traffic, drift, alerts and "
                        "the champion/challenger retraining loop.", rq="Engine")

reg = Registry(cfg)
versions = reg.versions(K)
champ = reg.champion(K)
if champ is None:
    st.info(f"No model is registered for K={K} yet. Register the study's recommended models with\n\n"
            f"`python scripts/mlops.py register --mode {cfg['data']['mode']}`")
    st.stop()

ms = settings(cfg)["monitor"]


@st.cache_data(ttl=30, show_spinner=False)
def _report(mode: str, k: int, days: float, _cfg: dict) -> dict:
    return monitor.check(_cfg, k, days, write=False)


@st.cache_data(ttl=30, show_spinner=False)
def _log(mode: str, k: int, days: float, _cfg: dict) -> pl.DataFrame:
    return load_predictions(log_dir(_cfg), days=days, k=k)


days = st.segmented_control("Live window", [1, 7, 30], default=int(ms["window_days"]) if ms["window_days"] in (1, 7, 30)
                            else 7, format_func=lambda d: f"{d} day{'s' if d > 1 else ''}", key="mlops_days") or 7
rep = _report(cfg["data"]["mode"], K, float(days), cfg)
log = _log(cfg["data"]["mode"], K, float(days), cfg)
acc, svc = rep.get("accuracy", {}), rep.get("service", {})

# --------------------------------------------------------------------------- KPIs
c = st.columns(4)
c[0].metric("Serving now", f"v{champ['version']}",
            f"{ui.label(champ['model'])} · test PR-AUC {champ['pr_auc']:.3f}" if champ.get("pr_auc")
            else ui.label(champ["model"]), delta_color="off", delta_arrow="off", help=champ.get("reason"))
c[1].metric("Visits scored", ui.fmt_int(rep["requests"]),
            f"p95 latency {svc['latency_p95_ms']:.1f} ms" if svc.get("latency_p95_ms") is not None else "no traffic yet",
            delta_color="off", delta_arrow="off")
if acc.get("pr_auc") is not None:
    c[2].metric("Live PR-AUC", f"{acc['pr_auc']:.3f}", f"95% CI {acc['pr_auc_low']:.2f}–{acc['pr_auc_high']:.2f} · "
                f"{acc['buyers']} buyers", delta_color="off", delta_arrow="off",
                help="From the visits whose outcome the shop reported back (POST /feedback).")
else:
    c[2].metric("Live PR-AUC", "–", "no outcomes reported yet", delta_color="off", delta_arrow="off")
status = {"ok": "Healthy", "warn": "Watch", "alert": "Alert", "no traffic": "No traffic"}.get(rep["status"], rep["status"])
c[3].metric("Status", status, f"{len(rep['alerts'])} message(s)", delta_color="off", delta_arrow="off")

for a in rep["alerts"]:
    (st.error if a["level"] == "alert" else st.warning)(f"**{a['kind'].title()}:** {a['message']}")

# --------------------------------------------------------------------------- traffic + drift
left, right = st.columns([1.3, 1], gap="large")
with left:
    st.subheader("Live traffic", anchor=False)
    if log.height:
        span = (log["ts"].max() - log["ts"].min()).total_seconds()
        every = "1m" if span < 6 * 3600 else "1h" if span < 3 * 86400 else "1d"
        t = (log.sort("ts").group_by_dynamic("ts", every=every)
             .agg(visits=pl.len(), buyers=pl.col("buyer").sum(), p95=pl.col("latency_ms").quantile(0.95)))
        fig = go.Figure(go.Bar(x=t["ts"], y=t["visits"], name="Visits scored", marker_color=pal[0],
                               customdata=list(zip(t["buyers"], t["p95"], strict=True)),
                               hovertemplate="%{x}<br>%{y} visits · %{customdata[0]} flagged as buyers<br>"
                                             "p95 latency %{customdata[1]:.1f} ms<extra></extra>"))
        ui.style(fig, height=300, legend=False)
        fig.update_yaxes(title=f"visits per {dict(zip(['1m', '1h', '1d'], ['minute', 'hour', 'day']))[every]}")
        fig.update_xaxes(type="category" if t.height < 4 else "date", showgrid=False,
                         tickformat="%d %b %H:%M" if every != "1d" else "%d %b")
        if t.height < 4:
            fig.update_traces(x=[f"{x:%d %b %H:%M}" for x in t["ts"]])
        ui.show(fig, key="mlops_traffic")
        st.caption(f"Flagged as likely buyers: **{svc['buyer_share']:.1%}** · latency p50 "
                   f"**{svc['latency_p50_ms']:.1f} ms**, p95 **{svc['latency_p95_ms']:.1f} ms** (model + features).")
    else:
        st.info("No scored visits in this window. Send traffic to the API, or simulate it:\n\n"
                f"`python scripts/mlops.py simulate --mode {cfg['data']['mode']} --k {K} --n 500`")
with right:
    st.subheader("Drift on live inputs (PSI)", anchor=False)
    d = pl.DataFrame(rep["drift"]) if rep["drift"] else pl.DataFrame()
    if d.height:
        d = d.head(10).reverse()
        colour = {"major": pal[3] if len(pal) > 3 else pal[1], "moderate": pal[1], "stable": ink["muted"], "n/a": ink["grid"]}
        fig = go.Figure(go.Bar(x=d["psi"], y=[f"{f}  {p:.2f}" for f, p in zip(d["feature"], d["psi"], strict=True)],
                               orientation="h", marker_color=[colour[s] for s in d["status"]],
                               hovertemplate="%{y}<extra></extra>"))
        for x, dash in ((ms["psi_warn"], "dot"), (ms["psi_alert"], "dash")):
            fig.add_vline(x=x, line=dict(color=ink["muted"], width=1, dash=dash))
        ui.style(fig, height=300, legend=False, left=180)
        fig.update_xaxes(title="PSI vs training", range=[0, max(0.3, float(d["psi"].max()) * 1.1)])
        ui.show(fig, key="mlops_drift")
        st.caption("Dotted line 0.10: moderate shift · dashed 0.25: major shift (alert).")
        if not rep.get("drift_judged"):
            st.caption(f"Fewer than {ms['min_requests']} visits: shown for information, no drift alerts yet.")
    else:
        st.info("Drift needs live traffic and a reference profile (saved by `mlops.py register`).")

# --------------------------------------------------------------------------- registry + retraining
st.divider()
st.subheader(f"Model registry · K = {K}", anchor=False)
rows = [{"Version": f"v{v['version']}", "Stage": v["stage"], "Model": ui.label(v["model"]),
         "Test PR-AUC": v.get("pr_auc"), "Registered": v["registered_at"][:16].replace("T", " "),
         "MLflow version": v.get("mlflow_version", ""), "Why": v.get("reason", "")} for v in reversed(versions)]
st.dataframe(pl.DataFrame(rows).to_pandas(), hide_index=True, width="stretch",
             column_config={"Test PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                            "Why": st.column_config.TextColumn(width="large")})

log_path = mlops_dir(cfg) / "retrain_log.jsonl"
decisions = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()] if log_path.exists() else []
decisions = [x for x in decisions if x["k"] == K and x["mode"] == cfg["data"]["mode"]]
if decisions:
    last = decisions[-1]
    word = "promoted" if last["promoted"] else "kept as challenger" if last["passed"] else "rejected"
    st.markdown(
        f"**Last retraining ({last['ts'][:16].replace('T', ' ')}, {last['reason']}):** a {ui.label(last['model'])} "
        f"challenger trained on the newer weeks scored PR-AUC **{last['challenger_pr_auc']:.4f}** against the "
        f"champion's **{last['champion_pr_auc']:.4f}** on the same {last['n']:,} test visits: gain "
        f"{last['gain']:+.4f} (95% CI {last['lower']:+.4f} to {last['upper']:+.4f}), so it was **{word}**.")

with st.expander("How the loop runs"):
    st.markdown(f"""
1. **Serve.** The API (`uvicorn src.api.app:app`) scores visits with the registered champion and logs each
   one with its features; the shop reports outcomes to `POST /feedback`.
2. **Monitor.** `python scripts/mlops.py monitor --mode {cfg['data']['mode']}` compares the last
   {ms['window_days']:g} days with the training reference: PSI per input (alert above {ms['psi_alert']}), and live
   PR-AUC once {ms['min_buyers']}+ buyers are known (alert when its whole 95 % CI is more than
   {ms['max_pr_auc_drop']:.0%} under the champion's test PR-AUC). Exit code 3 on an alert.
3. **Retrain.** `python scripts/mlops.py retrain --k {K}` trains a challenger on the newer weeks; it replaces the
   champion only if it is not worse (paired bootstrap on the same visits). `--retrain-on-alert` chains 2 and 3.
4. **Reload.** `POST /admin/reload` makes the API pick up a new champion; `mlops.py rollback --k {K}` undoes it.

Prometheus scrapes `/metrics`, Grafana shows it, and MLflow keeps every run and model version
(`docker compose --profile mlops up`).""")
