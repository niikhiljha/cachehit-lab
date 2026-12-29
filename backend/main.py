"""FastAPI backend for CacheHit Lab (local / self-hosted use).

Run: uvicorn main:app --reload   (from backend/)
The public site uses the same engine via api/simulate.py on Vercel.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .engine import DEFAULTS, PRESETS, simulate
except ImportError:  # running inside backend/ directly
    from engine import DEFAULTS, PRESETS, simulate

app = FastAPI(title="CacheHit Lab", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


class SimulateRequest(BaseModel):
    queries_per_day: float = Field(default=DEFAULTS["queries_per_day"],
                                   gt=0, le=1_000_000_000)
    repeat_share_pct: float = Field(default=DEFAULTS["repeat_share_pct"],
                                    ge=0, le=100)
    repeat_sim_mean: float = Field(default=DEFAULTS["repeat_sim_mean"],
                                   ge=0, le=1)
    repeat_sim_sd: float = Field(default=DEFAULTS["repeat_sim_sd"],
                                 gt=0, le=1)
    other_sim_mean: float = Field(default=DEFAULTS["other_sim_mean"],
                                  ge=0, le=1)
    other_sim_sd: float = Field(default=DEFAULTS["other_sim_sd"], gt=0, le=1)
    threshold: float = Field(default=DEFAULTS["threshold"], ge=0, le=1)
    cache_entries: float = Field(default=DEFAULTS["cache_entries"],
                                 ge=0, le=100_000_000)
    unique_topics_per_day: float = Field(
        default=DEFAULTS["unique_topics_per_day"], gt=0, le=100_000_000)
    ttl_hours: float = Field(default=DEFAULTS["ttl_hours"], ge=0, le=8760)
    llm_cost_per_query_usd: float = Field(
        default=DEFAULTS["llm_cost_per_query_usd"], ge=0, le=1000)
    embed_cost_per_query_usd: float = Field(
        default=DEFAULTS["embed_cost_per_query_usd"], ge=0, le=100)
    wrong_answer_penalty_usd: float = Field(
        default=DEFAULTS["wrong_answer_penalty_usd"], ge=0, le=1_000_000)
    llm_latency_s: float = Field(default=DEFAULTS["llm_latency_s"],
                                 ge=0, le=600)
    cache_latency_ms: float = Field(default=DEFAULTS["cache_latency_ms"],
                                    ge=0, le=10000)
    embed_latency_ms: float = Field(default=DEFAULTS["embed_latency_ms"],
                                    ge=0, le=10000)
    max_false_hit_pct: float = Field(default=DEFAULTS["max_false_hit_pct"],
                                     ge=0, le=100)


@app.get("/health")
def health():
    return {"ok": True, "service": "cachehit-lab"}


@app.get("/defaults")
def defaults():
    return {"defaults": DEFAULTS,
            "presets": {k: v["label"] for k, v in PRESETS.items()}}


@app.post("/simulate")
def simulate_endpoint(req: SimulateRequest):
    return simulate(req.model_dump())
