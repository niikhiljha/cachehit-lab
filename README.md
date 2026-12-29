# CacheHit Lab

**Will a semantic cache actually save you money, or quietly serve wrong answers?**

Live demo: https://cachehit-lab.vercel.app

A semantic cache answers near-duplicate questions from memory instead of
calling the LLM again. Done well it cuts cost and latency hard. Done with
the similarity threshold set too low, it serves one user's answer to a
different question — and the "savings" quietly turn into wrong answers.

CacheHit Lab lets you put your own traffic in and see the real trade-off
before you build anything: hit rate, gross savings, the wrong-answer
bill, net value, latency, the threshold that makes it pay, and how many
near-duplicate queries you need just to break even.

## What you can do with it

- Start from a preset (Support FAQ bot, Coding assistant, Legal
  research, E-commerce search) or enter your own traffic.
- Drag the similarity threshold and watch savings and wrong answers move
  against each other, in the headline numbers, the chart and the sweep
  table (click any row to try that threshold).
- Set a wrong-answer ceiling; the recommendation is the threshold with
  the best net value that stays inside it — or a plain statement that no
  threshold qualifies.
- Cross-check the browser maths against the server API, copy a report,
  copy a share link that carries your exact inputs, or download JSON,
  CSV (the full threshold sweep) and a Markdown report.

## How the model works

Every query is embedded for the lookup, so you pay the embedding cost on
**every** query, hit or miss.

- A share of queries are near-duplicates of an earlier query. Their
  similarity to the cached original is modelled as
  Normal(`repeat_sim_mean`, `repeat_sim_sd`). A hit here is a good hit.
- The rest are genuinely new questions, with similarity to the nearest
  cached entry modelled as Normal(`other_sim_mean`, `other_sim_sd`). A
  hit here serves a stranger's answer: a wrong answer, charged at your
  `wrong_answer_penalty_usd`.
- A repeat only hits if the original is still cached. Coverage is
  approximated as:

  ```
  coverage = min(1, cache_entries / unique_topics_per_day)
             * (1 - exp(-ttl_hours / 24))
  ```

  i.e. the cache holds that fraction of a day's distinct topics, and
  entries fade against the TTL with a 24-hour time constant.

Savings are the LLM calls avoided minus embedding spend. Net value
subtracts the wrong-answer bill. Break-even is the smallest
near-duplicate share (scanned 0–95% in 0.5 steps) at which net value
reaches zero at your chosen threshold.

### Honest limits

Real similarity distributions are not perfectly normal, coverage is the
approximation above, and one penalty number cannot capture every kind of
harm a wrong answer does. This is a sizing tool: use it to decide whether
a cache is worth building and roughly where the threshold belongs, then
measure your own similarity distributions from real traffic and plug
them in.

## Run locally

Static site + serverless API deploy as-is on Vercel (`index.html`,
`api/simulate.py`, `vercel.json`). The same engine also runs as a
FastAPI backend:

```bash
pip install -r requirements.txt
cd backend && uvicorn main:app --reload
```

Endpoints: `GET /health`, `GET /defaults`, `POST /simulate`.
On the deployed site the equivalent is `POST /api/simulate`.

```bash
curl -X POST localhost:8000/simulate -H 'Content-Type: application/json' \
  -d '{"queries_per_day": 50000, "repeat_share_pct": 30, "threshold": 0.92,
       "llm_cost_per_query_usd": 0.08, "wrong_answer_penalty_usd": 5}'
```

The response contains your inputs, the derived numbers at your
threshold, the full 0.70–0.99 sweep, the recommended threshold,
break-even repeat share and a plain-words verdict.

## Tests

```bash
python -m pytest tests/ -q
```

## Tech

Python + FastAPI backend, a dependency-free single-file frontend, and a
Vercel serverless function — all three running identical maths, which is
what the in-page "Cross-check on server" button verifies.

Built by Nikhil Kumar Jha, Software Engineer —
[github.com/niikhiljha](https://github.com/niikhiljha). MIT licensed.
