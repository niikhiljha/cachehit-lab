"""CacheHit Lab engine tests."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.engine import DEFAULTS, PRESETS, simulate  # noqa: E402


def cfg(**over):
    base = dict(DEFAULTS)
    base.update(over)
    return base


def test_threshold_extremes():
    loose = simulate(cfg(threshold=0.70))["result"]
    strict = simulate(cfg(threshold=0.99))["result"]
    assert loose["hit_rate"] > strict["hit_rate"]
    assert loose["false_hit_rate"] > strict["false_hit_rate"]
    # At 0.99 with repeat mean 0.93/sd 0.04, almost nothing hits.
    assert strict["hit_rate"] < 0.05
    for r in (loose, strict):
        assert 0.0 <= r["hit_rate"] <= 1.0
        assert abs(r["hit_rate"] + r["miss_rate"] - 1.0) < 1e-12


def test_coverage_bounds():
    # No cache entries or zero TTL -> no coverage, no hits at all.
    assert simulate(cfg(cache_entries=0))["result"]["hit_rate"] == 0.0
    assert simulate(cfg(ttl_hours=0))["result"]["hit_rate"] == 0.0
    # Huge cache + long TTL -> coverage approaches but never exceeds 1.
    big = simulate(cfg(cache_entries=10**7, ttl_hours=8760))["result"]
    assert 0.99 < big["coverage"] <= 1.0
    # Coverage formula, hand-checked.
    r = simulate(cfg(cache_entries=1500, unique_topics_per_day=3000,
                     ttl_hours=24))["result"]
    assert abs(r["coverage"] - 0.5 * (1 - math.exp(-1))) < 1e-12


def test_false_hits_rise_as_threshold_drops():
    sweep = simulate(cfg())["sweep"]
    false = [row["false_hit_rate"] for row in sweep]
    # Sweep runs 0.70 -> 0.99, so false hits must never increase.
    assert all(a >= b for a, b in zip(false, false[1:]))
    assert false[0] > false[-1]


def test_sweep_hit_rate_monotonic():
    sweep = simulate(cfg())["sweep"]
    assert len(sweep) == 30
    assert sweep[0]["threshold"] == 0.70 and sweep[-1]["threshold"] == 0.99
    hits = [row["hit_rate"] for row in sweep]
    assert all(a >= b for a, b in zip(hits, hits[1:]))


def test_recommendation_respects_ceiling():
    out = simulate(cfg(max_false_hit_pct=0.01))
    rec = out["recommended"]
    if rec["qualifies"]:
        assert rec["false_hit_pct"] <= 0.01
    # Recommended is the best net value among qualifying rows.
    qualifying = [r for r in out["sweep"] if r["false_hit_pct"] <= 0.01]
    if qualifying:
        assert rec["net_value_per_day"] == max(
            r["net_value_per_day"] for r in qualifying)


def test_recommendation_none_qualifies():
    # Unrelated questions nearly identical to repeats + impossible ceiling.
    out = simulate(cfg(other_sim_mean=0.85, other_sim_sd=0.15,
                       max_false_hit_pct=0.0))
    assert out["recommended"]["qualifies"] is False
    assert out["recommended"]["threshold"] == 0.99  # strictest


def test_break_even_sanity():
    out = simulate(cfg())
    be = out["break_even_repeat_share_pct"]
    assert be is not None and 0 <= be <= 95
    # At the break-even share net >= 0; half a point below it (if any) < 0.
    at = simulate(cfg(repeat_share_pct=be))["result"]["net_value_per_day"]
    assert at >= 0
    if be > 0:
        below = simulate(cfg(repeat_share_pct=be - 0.5))["result"]
        assert below["net_value_per_day"] < 0


def test_break_even_never_when_embedding_costly():
    # Embedding lookup costs more than the LLM call itself: never pays.
    out = simulate(cfg(embed_cost_per_query_usd=0.05,
                       llm_cost_per_query_usd=0.01))
    assert out["break_even_repeat_share_pct"] is None


def test_cost_maths_hand_checked():
    # Force a known hit rate: coverage 1-ish via huge cache/long TTL is
    # messy, so instead verify the accounting identities exactly.
    c = cfg(queries_per_day=10000, llm_cost_per_query_usd=0.02,
            embed_cost_per_query_usd=0.001, wrong_answer_penalty_usd=3.0)
    r = simulate(c)["result"]
    assert abs(r["baseline_cost_per_day"] - 200.0) < 1e-9
    expected_cost = 10000 * (0.001 + r["miss_rate"] * 0.02)
    assert abs(r["cost_with_cache_per_day"] - expected_cost) < 1e-9
    assert abs(r["savings_per_day"]
               - (200.0 - expected_cost)) < 1e-9
    expected_net = r["savings_per_day"] - r["wrong_answers_per_day"] * 3.0
    assert abs(r["net_value_per_day"] - expected_net) < 1e-9
    assert abs(r["net_value_per_month"] - r["net_value_per_day"] * 30) < 1e-9
    expected_lat = 0.030 + r["hit_rate"] * 0.040 + r["miss_rate"] * 2.5
    assert abs(r["avg_latency_s"] - expected_lat) < 1e-12


def test_zero_repeat_share_no_true_hits():
    r = simulate(cfg(repeat_share_pct=0))["result"]
    assert r["true_hit_rate"] == 0.0
    assert r["true_hits_per_day"] == 0.0
    # Any hits are false hits.
    assert r["hit_rate"] == r["false_hit_rate"]


def test_penalty_makes_optimum_stricter():
    cheap = simulate(cfg(wrong_answer_penalty_usd=0.0,
                         max_false_hit_pct=100))["recommended"]
    pricey = simulate(cfg(wrong_answer_penalty_usd=500.0,
                          max_false_hit_pct=100))["recommended"]
    assert pricey["threshold"] >= cheap["threshold"]


def test_presets_sane():
    assert set(PRESETS) == {"support_faq", "coding_assistant",
                            "legal_research", "ecommerce_search"}
    for preset in PRESETS.values():
        p = {k: v for k, v in preset.items() if k != "label"}
        out = simulate(p)
        r = out["result"]
        assert 0.0 <= r["hit_rate"] <= 1.0
        assert r["wrong_answers_per_day"] >= 0
        assert out["verdict"] in ("worth_it", "marginal", "not_worth_it")
    # Legal: huge penalty must keep recommended wrong answers tiny.
    legal = {k: v for k, v in PRESETS["legal_research"].items()
             if k != "label"}
    rec = simulate(legal)["recommended"]
    assert rec["false_hit_pct"] <= legal["max_false_hit_pct"]


def test_embedding_cost_can_make_it_not_worth_it():
    out = simulate(cfg(repeat_share_pct=2, embed_cost_per_query_usd=0.005,
                       llm_cost_per_query_usd=0.01))
    assert out["result"]["net_value_per_day"] < 0
    assert out["verdict"] == "not_worth_it"


def test_defaults_fill_missing_inputs():
    out = simulate({"queries_per_day": 5000})
    assert out["inputs"]["queries_per_day"] == 5000
    assert out["inputs"]["threshold"] == DEFAULTS["threshold"]
    assert simulate()["inputs"] == DEFAULTS
