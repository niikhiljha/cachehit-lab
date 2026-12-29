"""CacheHit Lab engine: will a semantic cache save money, or serve wrong answers?

Expected-value model. The same maths runs in the browser (index.html),
the Vercel serverless function (api/simulate.py) and this FastAPI
backend, so the live "cross-check on server" button can prove they agree.

Model in plain words
--------------------
Every query is embedded (you pay the embedding cost on every query) and
compared with the nearest cached entry. If the similarity is at or above
your threshold, the cached answer is served and the LLM is never called.

- A share of your queries (`repeat_share_pct`) are near-duplicates of an
  earlier query. Their similarity to the cached original is modelled as
  Normal(repeat_sim_mean, repeat_sim_sd). A hit here is a good hit.
- The rest are genuinely new questions. Their similarity to the nearest
  cached entry is Normal(other_sim_mean, other_sim_sd). A hit here means
  a stranger's answer gets served: a wrong answer, charged at
  `wrong_answer_penalty_usd` each.
- Not every repeat can hit: the original may not be in the cache, or may
  have expired. Coverage is approximated as

      coverage = min(1, cache_entries / unique_topics_per_day)
                 * (1 - exp(-ttl_hours / 24))

  i.e. the cache holds that fraction of a day's distinct topics, and
  entries fade with a 24-hour time constant against the TTL. It is an
  approximation, documented as such in the UI and README.
"""
from __future__ import annotations

import math

DEFAULTS = dict(
    queries_per_day=20000,
    repeat_share_pct=55,
    repeat_sim_mean=0.93,
    repeat_sim_sd=0.04,
    other_sim_mean=0.55,
    other_sim_sd=0.08,
    threshold=0.90,
    cache_entries=5000,
    unique_topics_per_day=3000,
    ttl_hours=72,
    llm_cost_per_query_usd=0.01,
    embed_cost_per_query_usd=0.0002,
    wrong_answer_penalty_usd=0.50,
    llm_latency_s=2.5,
    cache_latency_ms=40,
    embed_latency_ms=30,
    max_false_hit_pct=1.0,
)

PRESETS = {
    "support_faq": dict(
        label="Support FAQ bot",
        **DEFAULTS,
    ),
    "coding_assistant": dict(
        label="Coding assistant",
        queries_per_day=50000, repeat_share_pct=30,
        repeat_sim_mean=0.92, repeat_sim_sd=0.05,
        other_sim_mean=0.60, other_sim_sd=0.09,
        threshold=0.92, cache_entries=20000, unique_topics_per_day=15000,
        ttl_hours=24, llm_cost_per_query_usd=0.08,
        embed_cost_per_query_usd=0.0005, wrong_answer_penalty_usd=5.0,
        llm_latency_s=6.0, cache_latency_ms=50, embed_latency_ms=35,
        max_false_hit_pct=0.5,
    ),
    "legal_research": dict(
        label="Legal research",
        queries_per_day=3000, repeat_share_pct=12,
        repeat_sim_mean=0.94, repeat_sim_sd=0.03,
        other_sim_mean=0.62, other_sim_sd=0.07,
        threshold=0.95, cache_entries=8000, unique_topics_per_day=2500,
        ttl_hours=168, llm_cost_per_query_usd=0.15,
        embed_cost_per_query_usd=0.001, wrong_answer_penalty_usd=250.0,
        llm_latency_s=8.0, cache_latency_ms=60, embed_latency_ms=40,
        max_false_hit_pct=0.05,
    ),
    "ecommerce_search": dict(
        label="E-commerce search",
        queries_per_day=2000000, repeat_share_pct=70,
        repeat_sim_mean=0.90, repeat_sim_sd=0.06,
        other_sim_mean=0.50, other_sim_sd=0.10,
        threshold=0.85, cache_entries=100000, unique_topics_per_day=60000,
        ttl_hours=12, llm_cost_per_query_usd=0.004,
        embed_cost_per_query_usd=0.0001, wrong_answer_penalty_usd=0.20,
        llm_latency_s=1.2, cache_latency_ms=25, embed_latency_ms=20,
        max_false_hit_pct=2.0,
    ),
}


def _phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _coverage(cfg):
    topics = cfg["unique_topics_per_day"]
    topics = topics if topics > 0 else 1.0
    return min(1.0, cfg["cache_entries"] / topics) * (
        1.0 - math.exp(-cfg["ttl_hours"] / 24.0))


def _at_threshold(cfg, t):
    """All derived numbers at one similarity threshold t."""
    qpd = cfg["queries_per_day"]
    repeat = min(100.0, max(0.0, cfg["repeat_share_pct"])) / 100.0
    sd_r = cfg["repeat_sim_sd"] if cfg["repeat_sim_sd"] > 0 else 1e-6
    sd_o = cfg["other_sim_sd"] if cfg["other_sim_sd"] > 0 else 1e-6
    cov = _coverage(cfg)

    p_repeat_hit = cov * (1.0 - _phi((t - cfg["repeat_sim_mean"]) / sd_r))
    true_hit_rate = repeat * p_repeat_hit
    false_hit_rate = (1.0 - repeat) * cov * (
        1.0 - _phi((t - cfg["other_sim_mean"]) / sd_o))
    hit_rate = true_hit_rate + false_hit_rate
    miss_rate = 1.0 - hit_rate

    baseline_day = qpd * cfg["llm_cost_per_query_usd"]
    cost_day = qpd * (cfg["embed_cost_per_query_usd"]
                      + miss_rate * cfg["llm_cost_per_query_usd"])
    savings_day = baseline_day - cost_day
    wrong_day = qpd * false_hit_rate
    net_day = savings_day - wrong_day * cfg["wrong_answer_penalty_usd"]

    avg_latency = (cfg["embed_latency_ms"] / 1000.0
                   + hit_rate * cfg["cache_latency_ms"] / 1000.0
                   + miss_rate * cfg["llm_latency_s"])
    base_latency = cfg["llm_latency_s"]

    return dict(
        threshold=t,
        coverage=cov,
        p_repeat_hit=p_repeat_hit,
        true_hit_rate=true_hit_rate,
        false_hit_rate=false_hit_rate,
        false_hit_pct=false_hit_rate * 100.0,
        hit_rate=hit_rate,
        miss_rate=miss_rate,
        hits_per_day=qpd * hit_rate,
        true_hits_per_day=qpd * true_hit_rate,
        wrong_answers_per_day=wrong_day,
        baseline_cost_per_day=baseline_day,
        cost_with_cache_per_day=cost_day,
        cost_with_cache_per_month=cost_day * 30.0,
        savings_per_day=savings_day,
        savings_per_month=savings_day * 30.0,
        savings_pct=(savings_day / baseline_day * 100.0
                     if baseline_day > 0 else 0.0),
        net_value_per_day=net_day,
        net_value_per_month=net_day * 30.0,
        avg_latency_s=avg_latency,
        baseline_latency_s=base_latency,
        latency_saved_pct=((base_latency - avg_latency) / base_latency * 100.0
                           if base_latency > 0 else 0.0),
    )


def _break_even_repeat_share(cfg):
    """Smallest repeat_share_pct (0-95, step 0.5) with net value >= 0
    at the chosen threshold, or None if it never breaks even."""
    for i in range(0, 191):
        share = i * 0.5
        trial = dict(cfg, repeat_share_pct=share)
        if _at_threshold(trial, cfg["threshold"])["net_value_per_day"] >= 0:
            return share
    return None


def simulate(cfg_in=None):
    cfg = dict(DEFAULTS)
    if cfg_in:
        for k in DEFAULTS:
            if k in cfg_in and cfg_in[k] is not None:
                cfg[k] = float(cfg_in[k])

    result = _at_threshold(cfg, cfg["threshold"])

    sweep = []
    for i in range(30):  # 0.70 .. 0.99 step 0.01
        t = round(0.70 + i * 0.01, 2)
        row = _at_threshold(cfg, t)
        sweep.append({k: row[k] for k in (
            "threshold", "hit_rate", "true_hit_rate", "false_hit_rate",
            "false_hit_pct", "wrong_answers_per_day", "savings_per_day",
            "net_value_per_day", "net_value_per_month", "avg_latency_s")})

    ceiling = cfg["max_false_hit_pct"]
    qualifying = [r for r in sweep if r["false_hit_pct"] <= ceiling]
    if qualifying:
        best = max(qualifying, key=lambda r: r["net_value_per_day"])
        recommended = dict(best, qualifies=True)
    else:
        recommended = dict(sweep[-1], qualifies=False)  # strictest: 0.99

    break_even = _break_even_repeat_share(cfg)

    if result["net_value_per_day"] <= 0:
        verdict = "not_worth_it"
        verdict_text = (
            "Not worth it at this threshold: after paying for embeddings "
            "and wrong answers, the cache loses money. Raise the "
            "threshold, or skip the cache.")
    elif result["false_hit_pct"] > ceiling:
        verdict = "marginal"
        verdict_text = (
            "Marginal, and risky: it saves money on paper, but wrong "
            "answers run above the ceiling you set. Tighten the "
            "threshold before trusting it.")
    elif result["savings_pct"] < 5.0:
        verdict = "marginal"
        verdict_text = (
            "Marginal: the cache pays for itself, but saves under 5% of "
            "your LLM bill. Worth it only if the latency win matters.")
    else:
        verdict = "worth_it"
        verdict_text = (
            "Worth it: real savings after embedding costs and wrong "
            "answers, with wrong answers inside your ceiling.")

    return dict(
        inputs=cfg,
        result=result,
        sweep=sweep,
        recommended=recommended,
        break_even_repeat_share_pct=break_even,
        verdict=verdict,
        verdict_text=verdict_text,
    )


# ---------------------------------------------------------------------------
# Vercel serverless handler. Everything above is an exact copy of
# backend/engine.py so browser, serverless and FastAPI maths cannot drift.
# ---------------------------------------------------------------------------
import json as _json
from http.server import BaseHTTPRequestHandler

_RANGES = [
    ("queries_per_day", 1, 1_000_000_000), ("repeat_share_pct", 0, 100),
    ("repeat_sim_mean", 0, 1), ("repeat_sim_sd", 0.0001, 1),
    ("other_sim_mean", 0, 1), ("other_sim_sd", 0.0001, 1),
    ("threshold", 0, 1), ("cache_entries", 0, 100_000_000),
    ("unique_topics_per_day", 1, 100_000_000), ("ttl_hours", 0, 8760),
    ("llm_cost_per_query_usd", 0, 1000),
    ("embed_cost_per_query_usd", 0, 100),
    ("wrong_answer_penalty_usd", 0, 1_000_000),
    ("llm_latency_s", 0, 600), ("cache_latency_ms", 0, 10000),
    ("embed_latency_ms", 0, 10000), ("max_false_hit_pct", 0, 100),
]


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = _json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {
            "ok": True, "service": "cachehit-lab",
            "usage": "POST JSON config to /api/simulate",
            "defaults": DEFAULTS,
            "presets": {k: v["label"] for k, v in PRESETS.items()},
        })

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            cfg = _json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(cfg, dict):
                raise ValueError("body must be a JSON object")
            for k, lo, hi in _RANGES:
                if k in cfg:
                    cfg[k] = max(lo, min(hi, float(cfg[k])))
            self._send(200, simulate(cfg))
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, *a):
        pass
