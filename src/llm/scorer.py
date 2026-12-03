"""Large language models as purchase predictors (zero-shot and few-shot), next to the ML and DL models.

The trained models in ``src/models`` learn from 1.3 M labelled visits. A general-purpose LLM
has seen none of them: here it reads the first K clicks of a visit written as text and is asked
whether the visit will end in a purchase. Its score is the probability it gives to the answer
"yes", read from the token probabilities of its first output token (Ollama ``logprobs``), so the
result is a continuous score that PR-AUC and the paired bootstrap can compare with the GRU and the
random forest on exactly the same visits. Nothing is fine-tuned.

* **zero-shot**: a description of the shop and the task, then the visit.
* **few-shot**: the same, preceded by a few solved example visits from the *training* weeks
  (half buyers, half not), given as earlier question/answer turns.

The visit text holds only what the tabular and sequence models see: the first K events (type,
category, brand, price, seconds since the previous event) and the start time. Purchases never
appear in it (sessions that buy within the first K clicks are excluded, as everywhere else).

Scores are cached per model and prompt in a Parquet file, so a long run can be stopped and resumed.
Everything runs locally through Ollama; no data leaves the machine.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from src.llm.providers import LLMError, setting

SYSTEM = (
    "You are an analyst for a large multi-category online marketplace (electronics, appliances, "
    "computers, apparel, furniture, kids' goods and more). You predict, from the first clicks of a "
    "visit, whether the visit will end with a purchase. About 1 in 10 such visits does."
)
QUESTION = ("These are the first {k} actions of a visit, in order. The visitor keeps browsing after them. "
            "Will this visit end with a purchase? Answer with one word: yes or no.")
YES, NO = {"yes", "y"}, {"no", "n"}
PROMPTS = ("zero", "few")


# --------------------------------------------------------------------------- visit text
def _money(x: float | None) -> str:
    return "unknown price" if x is None or not math.isfinite(x) else f"${x:,.2f}"


def visit_text(events: pl.DataFrame) -> str:
    """One visit's prefix as plain text. ``events``: rows of one session, any order."""
    ev = events.sort("pos")
    start = ev["event_time"][0]
    lines = [f"Visit started on a {start:%A} at {start:%H:%M} UTC."]
    prev = None
    for row in ev.iter_rows(named=True):
        cat = row.get("category_code") or "uncategorised product"
        brand = row.get("brand") or "unknown brand"
        if brand == "unknown":
            brand = "unknown brand"
        if cat == "unknown":
            cat = "uncategorised product"
        gap = "" if prev is None else f" (+{max(0, int((row['event_time'] - prev).total_seconds()))} s)"
        lines.append(f"{row['pos']}. {row['event_type']}: {cat}, {brand}, {_money(row['price'])}{gap}")
        prev = row["event_time"]
    return "\n".join(lines)


def visit_texts(prefix_events: pl.DataFrame, sessions: Iterable[str] | None = None) -> dict[str, str]:
    """``{user_session: text}`` for the given sessions (all sessions in the frame by default)."""
    ev = prefix_events if sessions is None else prefix_events.filter(
        pl.col("user_session").is_in(pl.Series(list(sessions)).implode()))
    return {s[0]: visit_text(g) for s, g in ev.group_by("user_session", maintain_order=True)}


# --------------------------------------------------------------------------- prompts
@dataclass(frozen=True)
class Shot:
    text: str
    bought: bool


def messages(text: str, k: int, shots: Sequence[Shot] = ()) -> list[dict]:
    """Chat messages for one visit: system, the solved examples (few-shot), then the question."""
    q = QUESTION.format(k=k)
    out = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        out += [{"role": "user", "content": f"{s.text}\n\n{q}"},
                {"role": "assistant", "content": "yes" if s.bought else "no"}]
    out.append({"role": "user", "content": f"{text}\n\n{q}"})
    return out


def pick_shots(texts: dict[str, str], labels: dict[str, int], n: int = 4, seed: int = 42) -> list[Shot]:
    """``n`` training examples, half buyers and half not, in a shuffled fixed order."""
    rng = np.random.default_rng(seed)
    pos = sorted(s for s, y in labels.items() if y == 1 and s in texts)
    neg = sorted(s for s, y in labels.items() if y == 0 and s in texts)
    if len(pos) < n // 2 or len(neg) < n - n // 2:
        raise ValueError("not enough labelled examples for the few-shot prompt")
    chosen = list(rng.choice(pos, n // 2, replace=False)) + list(rng.choice(neg, n - n // 2, replace=False))
    rng.shuffle(chosen)
    return [Shot(texts[s], labels[s] == 1) for s in chosen]


# --------------------------------------------------------------------------- scoring
def p_yes(top_logprobs: Sequence[dict]) -> float:
    """P(yes) from the first token's top alternatives, renormalised over the yes/no answers.

    Tokens are matched case-insensitively without spaces or punctuation ("Yes", " yes", "YES").
    A very confident model may leave "yes" out of the listed alternatives entirely; its probability
    is then below the least likely listed token, so half of that token's probability is used as a
    stand-in (keeps such visits ordered instead of tied at 0). NaN when neither answer is listed.
    """
    yes = no = 0.0
    floor = math.inf
    for t in top_logprobs or []:
        tok = str(t.get("token", "")).strip().strip(".,!:;\"'").lower()
        p = math.exp(float(t.get("logprob", -math.inf)))
        floor = min(floor, p)
        if tok in YES:
            yes += p
        elif tok in NO:
            no += p
    if yes == 0 and no > 0 and math.isfinite(floor):
        yes = floor / 2
    return yes / (yes + no) if yes + no > 0 else math.nan


@dataclass
class Scored:
    user_session: str
    p_yes: float
    answer: str
    seconds: float


class LLMScorer:
    """Scores visits with one local Ollama model: P(answer = yes)."""

    def __init__(self, model: str, k: int, shots: Sequence[Shot] = (), host: str | None = None,
                 top_logprobs: int = 20, client: httpx.Client | None = None) -> None:
        self.model, self.k, self.shots = model, k, list(shots)
        self.host = (host or setting("OLLAMA_HOST")).rstrip("/")
        self.top_logprobs = top_logprobs
        self.client = client or httpx.Client(timeout=300.0)

    def score(self, session: str, text: str) -> Scored:
        start = time.perf_counter()
        try:
            r = self.client.post(f"{self.host}/api/chat", json={
                "model": self.model, "stream": False, "think": False, "keep_alive": "30m",
                "messages": messages(text, self.k, self.shots),
                "logprobs": True, "top_logprobs": self.top_logprobs,
                "options": {"temperature": 0, "num_predict": 1, "num_ctx": 4096, "seed": 0},
            })
            r.raise_for_status()
            body = r.json()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        lp = body.get("logprobs") or []
        top = lp[0].get("top_logprobs", []) if lp else []
        return Scored(session, p_yes(top), body.get("message", {}).get("content", "").strip(),
                      time.perf_counter() - start)


# --------------------------------------------------------------------------- cached batch runs
SCHEMA = {"user_session": pl.String, "p_yes": pl.Float64, "answer": pl.String, "seconds": pl.Float64}


def load_cache(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=SCHEMA)


def score_many(scorer: LLMScorer, texts: dict[str, str], cache: Path, workers: int = 4, chunk: int = 200,
               progress: Callable[[int, int], None] | None = None) -> pl.DataFrame:
    """Score every visit not yet in ``cache`` (``workers`` requests at a time), saving after each chunk.

    Returns the cached scores for exactly the sessions in ``texts``.
    """
    done = load_cache(cache)
    todo = [s for s in texts if s not in set(done["user_session"].to_list())]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            rows = list(pool.map(lambda s: scorer.score(s, texts[s]), part))
            new = pl.DataFrame([r.__dict__ for r in rows], schema=SCHEMA)
            done = pl.concat([done, new])
            done.write_parquet(cache)
            if progress:
                progress(min(i + chunk, len(todo)), len(todo))
    return done.filter(pl.col("user_session").is_in(pl.Series(list(texts)).implode()))


def latency(scorer: LLMScorer, texts: dict[str, str], n: int = 100) -> dict[str, float]:
    """Per-visit latency at batch size 1 (one request at a time), like the RQ4 benchmark."""
    items = list(texts.items())[:n]
    scorer.score(*items[0])                                   # warm-up: load the model
    secs = np.array([scorer.score(s, t).seconds for s, t in items]) * 1000
    return {"latency_p50_ms": float(np.percentile(secs, 50)), "latency_p95_ms": float(np.percentile(secs, 95)),
            "n_latency": len(secs)}
