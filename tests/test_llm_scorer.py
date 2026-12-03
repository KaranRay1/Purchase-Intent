"""LLM purchase scorer: visit text, prompts, P(yes) from token probabilities, cached batch scoring.

A fake Ollama (httpx.MockTransport) answers, so no model or server is needed.
"""

import json
import math
from datetime import datetime, timezone

import httpx
import numpy as np
import polars as pl
import pytest

from src.llm.scorer import LLMScorer, Shot, messages, p_yes, pick_shots, score_many, visit_text, visit_texts


def events(session="s1", n=3):
    t0 = datetime(2020, 4, 7, 14, 5, tzinfo=timezone.utc)
    return pl.DataFrame({
        "user_session": [session] * n,
        "event_time": [t0.replace(second=10 * i) for i in range(n)],
        "event_type": ["view", "cart", "view"][:n],
        "category_code": ["electronics.smartphone", None, "unknown"][:n],
        "brand": ["apple", "unknown", None][:n],
        "price": [999.0, 12.5, float("nan")][:n],
        "pos": list(range(1, n + 1)),
    })


def test_visit_text_lists_events_in_order_with_gaps():
    text = visit_text(events().reverse())
    lines = text.splitlines()
    assert lines[0] == "Visit started on a Tuesday at 14:05 UTC."
    assert lines[1] == "1. view: electronics.smartphone, apple, $999.00"
    assert lines[2] == "2. cart: uncategorised product, unknown brand, $12.50 (+10 s)"
    assert lines[3].startswith("3. view: uncategorised product, unknown brand, unknown price")
    assert "purchase" not in text


def test_visit_texts_one_per_session():
    ev = pl.concat([events("a"), events("b", 2)])
    out = visit_texts(ev, ["b"])
    assert list(out) == ["b"] and out["b"].count("\n") == 2


def test_messages_put_shots_before_the_question():
    m = messages("VISIT", 5, [Shot("EX1", True), Shot("EX2", False)])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[2]["content"] == "yes" and m[4]["content"] == "no"
    assert m[-1]["content"].startswith("VISIT") and "first 5 actions" in m[-1]["content"]


def test_pick_shots_balanced_and_deterministic():
    texts = {f"s{i}": f"t{i}" for i in range(20)}
    labels = {f"s{i}": int(i < 5) for i in range(20)}
    a, b = pick_shots(texts, labels, 4, seed=1), pick_shots(texts, labels, 4, seed=1)
    assert a == b and sum(s.bought for s in a) == 2
    with pytest.raises(ValueError):
        pick_shots(texts, {s: 0 for s in texts}, 4)


@pytest.mark.parametrize("top, expected", [
    ([{"token": "Yes", "logprob": math.log(0.6)}, {"token": " no", "logprob": math.log(0.2)}], 0.75),
    ([{"token": "yes", "logprob": math.log(0.3)}, {"token": "Yes", "logprob": math.log(0.3)},
      {"token": "No", "logprob": math.log(0.4)}], 0.6),
    ([{"token": "no", "logprob": math.log(0.9)}, {"token": "maybe", "logprob": math.log(0.02)}], 0.01 / 0.91),
])
def test_p_yes(top, expected):
    assert p_yes(top) == pytest.approx(expected)


def test_p_yes_nan_without_an_answer():
    assert math.isnan(p_yes([{"token": "The", "logprob": -0.1}])) and math.isnan(p_yes([]))


def fake_ollama(p_by_visit):
    """Answers /api/chat with P(yes) looked up from the visit text."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        p = p_by_visit[body["messages"][-1]["content"].split("\n\n")[0]]
        top = [{"token": "yes", "logprob": math.log(p)}, {"token": "no", "logprob": math.log(1 - p)}]
        return httpx.Response(200, json={"message": {"content": "yes" if p > 0.5 else "no"},
                                         "logprobs": [{"token": "no", "logprob": 0, "top_logprobs": top}]})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_scorer_reads_p_yes_and_asks_for_one_token():
    client, seen = fake_ollama({"visit A": 0.8})
    r = LLMScorer("m", 5, client=client, host="http://x").score("s", "visit A")
    assert r.p_yes == pytest.approx(0.8) and r.answer == "yes"
    assert seen[0]["logprobs"] is True and seen[0]["options"]["num_predict"] == 1
    assert seen[0]["options"]["temperature"] == 0 and seen[0]["think"] is False


def test_score_many_caches_and_resumes(tmp_path):
    client, seen = fake_ollama({"visit A": 0.9, "visit B": 0.1, "visit C": 0.5})
    scorer = LLMScorer("m", 5, client=client, host="http://x")
    cache = tmp_path / "c.parquet"
    first = score_many(scorer, {"a": "visit A", "b": "visit B"}, cache, workers=2, chunk=1)
    assert len(seen) == 2 and first.height == 2
    out = score_many(scorer, {"a": "visit A", "b": "visit B", "c": "visit C"}, cache)
    assert len(seen) == 3                                    # only the new visit was asked
    got = dict(zip(out["user_session"], out["p_yes"]))
    assert np.allclose([got["a"], got["b"], got["c"]], [0.9, 0.1, 0.5])
    assert set(score_many(scorer, {"b": "visit B"}, cache)["user_session"]) == {"b"}
