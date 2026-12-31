# CacheHit Lab

Answer repeat questions from memory. Save money and time.

**Live demo: https://cachehit-lab.vercel.app**

Imagine you have a customer support bot. Thousands of people ask when their
refund will arrive. Each person asks in different words. The meaning stays
the same. Reusing the first answer saves money. The risk is giving that
answer to a similar question that needed a different one. CacheHit Lab puts
numbers on both sides before you build anything.

## What you can do with it

- Start from a preset or enter your own traffic. Presets cover a support
  bot and a coding assistant. Legal research and shop search are included
  too.
- Move the similarity cut off and watch the results change. Savings and
  wrong answers move against each other.
- Set a limit for wrong answers. The page recommends the cut off with the
  best net value inside that limit. If no cut off qualifies it says so
  plainly.
- Check the browser maths against the server API. You can copy a report or
  a share link. Downloads are available as JSON and CSV. A Markdown report
  is available too.

## How the model works

Every query pays the embedding cost for the lookup. That cost applies to
hits and misses alike.

- Some queries repeat an earlier question. Their similarity to the saved
  question follows a normal distribution. A hit here is a good hit.
- The rest are new questions. A hit here serves the wrong answer. That
  mistake is charged at the penalty you set.
- A repeat can only hit if the first answer is still saved. Coverage is
  estimated with this formula:

  ```text
  coverage = min(1, cache_entries / unique_topics_per_day)
             * (1 - exp(-ttl_hours / 24))
  ```

Savings are the model calls avoided minus embedding spend. Net value also
subtracts the wrong answer bill. Break-even is the smallest repeat share
from 0% to 95% where net value reaches zero.

### Honest limits

Real similarity patterns are not perfectly normal. Coverage is an estimate.
One penalty number cannot capture every kind of harm. Use this page to size
the idea before you build. Then measure your own traffic and put those
numbers in.

## Run locally

The static site and serverless API deploy on Vercel. The same engine also
runs as a FastAPI backend.

```bash
pip install -r requirements.txt
cd backend && uvicorn main:app --reload
python -m pytest tests/ -q
```

Endpoints are `GET /health` and `GET /defaults`. The main endpoint is
`POST /simulate`. On the deployed site it is `POST /api/simulate`.

```bash
curl -X POST localhost:8000/simulate -H 'Content-Type: application/json' \
  -d '{"queries_per_day": 50000, "repeat_share_pct": 30, "threshold": 0.92,
       "llm_cost_per_query_usd": 0.08, "wrong_answer_penalty_usd": 5}'
```

The response contains your inputs and the numbers at your cut off. It also
contains the full sweep from 0.70 to 0.99. A plain words verdict is
included.

Built by **Nikhil Kumar Jha**, Software Engineer.
[github.com/niikhiljha](https://github.com/niikhiljha). MIT licensed.
