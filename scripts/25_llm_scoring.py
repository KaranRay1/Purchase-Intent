"""Step 25: can a large language model predict purchases? LLMs next to the ML and DL models.

Needs steps 1 and 3 for the mode (prefix events and the saved predictions of the 7 trained
models) and Ollama with the chosen models pulled (``ollama pull llama3.1:8b``, ``qwen3:14b``).
See ``src/llm/scorer.py`` for how a visit becomes text and how P(yes) is read.

An LLM costs ~0.2–0.4 s per visit, so it scores a random sample of the test weeks (default
10,000 visits; random, so the buyer rate is the test rate) plus a smaller validation sample used
only to pick its F1 threshold. Every trained model is evaluated on exactly the same test visits,
and each LLM is compared with the GRU, the random forest, logistic regression and the rule
baseline by a paired bootstrap on those visits (Holm-corrected). Latency is measured one visit at
a time, like the RQ4 benchmark. Few-shot examples come from the training weeks only.

Scores are cached in ``data/interim/llm_scores/`` so a stopped run resumes where it left off.

Writes ``llm_scoring`` and ``llm_scoring_tests`` (CSV) and ``llm_scoring_summary`` (JSON) to
``results/tables``, and the per-visit LLM scores to ``llm_scoring_scores`` (Parquet).

Examples::

    python scripts/25_llm_scoring.py --mode full --set data.session_sample_fraction=0.1
    python scripts/25_llm_scoring.py --mode full --set data.session_sample_fraction=0.1 --n-test 500 --n-val 200
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, print_table, setup, stage  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.config import processed_dir_for_k, resolve_path  # noqa: E402
from src.evaluation.metrics import classification_metrics, tune_threshold  # noqa: E402
from src.evaluation.statistics import bootstrap_ci, holm, paired_bootstrap  # noqa: E402
from src.llm.providers import OllamaProvider  # noqa: E402
from src.llm.scorer import PROMPTS, SYSTEM, LLMScorer, latency, pick_shots, score_many, visit_texts  # noqa: E402
from src.serving.predictor import available_runs  # noqa: E402
from src.serving.results import ResultStore  # noqa: E402

TRAINED = ["rule_based", "logistic_regression", "random_forest", "lightgbm", "mlp", "tabnet", "gru"]
FAMILY = {"rule_based": "baseline", "logistic_regression": "ML", "random_forest": "ML", "lightgbm": "ML",
          "mlp": "DL", "tabnet": "DL", "gru": "DL"}
RIVALS = ["gru", "random_forest", "logistic_regression", "rule_based"]


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-").replace(".", "_")


def samples(cfg, k: int, n_test: int, n_val: int, n_pool: int, seed: int) -> dict[str, pl.DataFrame]:
    d = processed_dir_for_k(cfg, k)
    lab = pl.read_parquet(d / "splits.parquet").join(
        pl.read_parquet(d / "sessions.parquet", columns=["user_session", "target_purchase"]), on="user_session")

    def take(split: str, n: int, s: int) -> pl.DataFrame:
        part = lab.filter(pl.col("split") == split).sort("user_session")
        return part.sample(min(n, part.height), seed=s, shuffle=True)

    return {"test": take("test", n_test, seed), "val": take("val", n_val, seed + 1), "train": take("train", n_pool, seed + 2)}


def trained_scores(cfg, k: int, ids: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Primary-seed val+test scores of the trained models for the sampled visits."""
    runs = available_runs(cfg)
    out = {}
    for m in TRAINED:
        r = runs.filter((pl.col("k") == k) & (pl.col("model") == m)) if runs.height else runs
        if not r.height:
            continue
        p = resolve_path(cfg, "runs_dir") / r["run_id"][0] / "predictions.parquet"
        if p.exists():
            out[m] = (pl.scan_parquet(p).select("user_session", "split", "score")
                      .join(ids.lazy().select("user_session"), on="user_session").collect())
    return out


def evaluate(name: str, family: str, prompt: str, y_test, s_test, y_val, s_val, boot: dict) -> dict:
    thr = tune_threshold(y_val, s_val) if len(y_val) else 0.5
    m = classification_metrics(y_test, s_test, thr)
    ci = bootstrap_ci(y_test, s_test, "pr_auc", **boot)
    return {"model": name, "family": family, "prompt": prompt, "n": len(y_test), "base_rate": m["base_rate"],
            "pr_auc": m["pr_auc"], "pr_auc_lower": ci["lower"], "pr_auc_upper": ci["upper"],
            "pr_auc_lift": m["pr_auc"] / m["base_rate"], "roc_auc": m["roc_auc"], "f1": m["f1"],
            "precision": m["precision"], "recall": m["recall"], "threshold": thr}


def main(argv: list[str] | None = None) -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--llms", nargs="+", default=["llama3.1:8b", "qwen3:14b"])
    p.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    p.add_argument("--n-test", type=int, default=10_000)
    p.add_argument("--n-val", type=int, default=2_000)
    p.add_argument("--shots", type=int, default=4, help="solved examples in the few-shot prompt")
    p.add_argument("--workers", type=int, default=1, help="parallel requests (Ollama usually answers one at a time)")
    p.add_argument("--latency-n", type=int, default=100)
    args = p.parse_args(argv)
    cfg = setup(args)
    seed, k = cfg["project"]["seeds"][0], args.k
    boot = {"n_resamples": cfg["evaluation"]["bootstrap"]["n_resamples"], "seed": seed}
    store = ResultStore(cfg)
    cache_dir = Path(resolve_path(cfg, "interim_dir")) / "llm_scores" / f"k{k}"

    provider = OllamaProvider()
    pulled = provider.models()
    llms = [m for m in args.llms if m in pulled or f"{m}:latest" in pulled]
    if not llms:
        raise SystemExit(f"None of {args.llms} is available in Ollama ({provider.host}). Pull one and retry.")
    for m in sorted(set(args.llms) - set(llms)):
        print(f"skip {m}: not pulled in Ollama")

    with stage(f"Samples and visit texts (K={k})"):
        smp = samples(cfg, k, args.n_test, args.n_val, 2_000, seed)
        ids = pl.concat([smp["test"], smp["val"], smp["train"]])
        ev = (pl.scan_parquet(processed_dir_for_k(cfg, k) / "prefix_events.parquet")
              .join(ids.lazy().select("user_session"), on="user_session").collect())
        texts = visit_texts(ev)
        pool = smp["train"]
        shots = pick_shots({s: texts[s] for s in pool["user_session"]},
                           dict(zip(pool["user_session"], pool["target_purchase"])), args.shots, seed)
        print(f"test {smp['test'].height:,} (buyer rate {smp['test']['target_purchase'].mean():.2%}), "
              f"val {smp['val'].height:,}; few-shot examples: {len(shots)} from training weeks")

    order = {s: i for i, s in enumerate(pl.concat([smp["test"], smp["val"]])["user_session"])}
    to_score = {s: texts[s] for s in order}
    test_ids, val_ids = smp["test"]["user_session"], smp["val"]["user_session"]
    y_test = smp["test"]["target_purchase"].to_numpy()
    y_val = smp["val"]["target_purchase"].to_numpy()

    rows, llm_scores, lat = [], {}, {}
    for model in llms:
        for prompt in args.prompts:
            name = f"{model} · {prompt}-shot"
            scorer = LLMScorer(model, k, shots if prompt == "few" else [])
            with stage(f"{name}: {len(to_score):,} visits"):
                cache = cache_dir / f"{slug(model)}_{prompt}.parquet"

                def show(done, total, n=name):
                    print(f"   {n}: {done:,}/{total:,}", flush=True)

                got = score_many(scorer, to_score, cache, args.workers, progress=show)
                lat[name] = latency(scorer, {s: texts[s] for s in test_ids[:args.latency_n]}, args.latency_n)
            sc = dict(zip(got["user_session"], got["p_yes"]))
            raw_t = np.array([sc.get(s, np.nan) for s in test_ids], dtype=float)
            raw_v = np.array([sc.get(s, np.nan) for s in val_ids], dtype=float)
            fill = float(np.nanmedian(raw_v)) if np.isfinite(raw_v).any() else 0.5   # rare unparsable answers
            s_t, s_v = np.where(np.isfinite(raw_t), raw_t, fill), np.where(np.isfinite(raw_v), raw_v, fill)
            row = evaluate(name, "LLM", prompt, y_test, s_t, y_val, s_v, boot)
            row.update(lat[name], invalid_share=float(np.mean(~np.isfinite(raw_t))),
                       distinct_scores=int(len(np.unique(s_t))))
            rows.append(row)
            llm_scores[name] = s_t

    with stage("Trained models on the same visits"):
        tr = trained_scores(cfg, k, pl.concat([smp["test"], smp["val"]]))
        eff = store.csv("rq4_efficiency")
        eff = {} if eff is None else {r["model"]: r for r in eff.filter(pl.col("k") == k).iter_rows(named=True)}
        base = {}
        for m, d in tr.items():
            sc = dict(zip(d["user_session"], d["score"]))
            s_t = np.array([sc[s] for s in test_ids], dtype=float)
            s_v = np.array([sc[s] for s in val_ids if s in sc], dtype=float)
            yv = np.array([y for s, y in zip(val_ids, y_val) if s in sc])
            row = evaluate(m, FAMILY[m], "trained", y_test, s_t, yv, s_v, boot)
            e = eff.get(m, {})
            row.update(latency_p50_ms=e.get("latency_b1_p50_ms"), latency_p95_ms=e.get("latency_b1_p95_ms"))
            rows.append(row)
            base[m] = s_t

    with stage("Paired tests: each LLM vs the trained models"):
        tests = []
        for name, s in llm_scores.items():
            for rival in RIVALS:
                if rival in base:
                    t = paired_bootstrap(y_test, s, base[rival], "pr_auc", **boot)
                    tests.append({"llm": name, "vs": rival, "llm_pr_auc": t["a"], "rival_pr_auc": t["b"],
                                  "diff": t["diff"], "lower": t["lower"], "upper": t["upper"], "p_value": t["p_value"]})
        for t, ph in zip(tests, holm([t["p_value"] for t in tests])):
            t["p_holm"] = ph
            t["significant"] = ph < cfg["evaluation"]["alpha"]

    table = pl.DataFrame(rows).sort("pr_auc", descending=True)
    out = Path(resolve_path(cfg, "tables_dir"))
    out.mkdir(parents=True, exist_ok=True)
    mode = cfg["data"]["mode"]
    table.write_csv(out / f"llm_scoring_{mode}.csv")
    pl.DataFrame(tests).write_csv(out / f"llm_scoring_tests_{mode}.csv")
    scores = pl.DataFrame({"user_session": test_ids, "y_true": y_test, **llm_scores})
    scores.write_parquet(out / f"llm_scoring_scores_{mode}.parquet")
    (out / f"llm_scoring_summary_{mode}.json").write_text(json.dumps({
        "k": k, "n_test": len(y_test), "n_val": len(y_val), "test_buyer_rate": float(y_test.mean()),
        "seed": seed, "llms": llms, "prompts": args.prompts, "shots": args.shots,
        "few_shot_labels": [int(s.bought) for s in shots], "system_prompt": SYSTEM,
        "example_visit": texts[test_ids[0]], "latency_n": args.latency_n,
        "note": "LLM latency measured one request at a time on this machine (Ollama, Apple GPU); "
                "trained-model latency from rq4_efficiency (CPU, 1 thread, batch 1).",
    }, indent=2))

    print_table(table.select("model", "family", "n", "pr_auc", "pr_auc_lower", "pr_auc_upper", "pr_auc_lift",
                             "roc_auc", "f1", "latency_p95_ms").to_dicts())
    if tests:
        print_table(tests, ["llm", "vs", "diff", "lower", "upper", "p_holm", "significant"])
    print(f"-> {out / f'llm_scoring_{mode}.csv'}")


if __name__ == "__main__":
    main()
