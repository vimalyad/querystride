---
title: QueryStride
emoji: 🗃️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# QueryStride

> An [OpenEnv](https://github.com/meta-pytorch/openenv) reinforcement-learning environment that teaches agents to **rewrite slow SQL into fast SQL** — verified against a real PostgreSQL database with `EXPLAIN ANALYZE`.

---

## ✨ What it does

You hand the environment a slow query and a Postgres connection string. The agent then has up to **N rewrite steps** to make it faster. Every rewrite is **executed against a real database**, and the reward is the actual measured speedup — no simulation, no synthetic cost models.

```
slow query  ──►  agent picks rewrite  ──►  EXPLAIN ANALYZE  ──►  reward = % faster
                       ▲                                              │
                       └──────────── new observation ◄────────────────┘
```

The environment auto-discovers schema, indexes, and statistics from `pg_catalog` / `information_schema` — **no upfront schema definition required**. Point it at any Postgres DB and go.

---

## 🧠 The 9 actions

Actions split into **structural rewrites** (available for matching SQL patterns) and **hint-based rewrites** (require the `pg_hint_plan` extension). The environment hides hint actions automatically when the extension isn't installed.

> ⚠️ **Heads up:** Actions **1, 2, and 3** (`add_index_hint`, `add_join_order_hint`, `add_join_method_hint`) only work if the [`pg_hint_plan`](https://github.com/ossc-db/pg_hint_plan) extension is installed on your Postgres instance. Without it, these actions are stripped from `legal_actions` and only the structural rewrites (4–9) are available to the agent.

| ID | Action | Requires | What it does |
|----|--------|----------|--------------|
| 1 | `add_index_hint` | `pg_hint_plan` | Force a specific index via `/*+ IndexScan(...) */` |
| 2 | `add_join_order_hint` | `pg_hint_plan` | Force join order via `/*+ Leading(...) */` |
| 3 | `add_join_method_hint` | `pg_hint_plan` | Force HashJoin / NestLoop / MergeJoin |
| 4 | `push_predicate` | — | Move a `WHERE` filter into the `JOIN ON` clause |
| 5 | `replace_subquery_with_join` | — | Rewrite `IN (SELECT ...)` as a `JOIN` |
| 6 | `remove_redundant_join` | — | Drop a `JOIN` whose columns are never referenced |
| 7 | `replace_select_star` | — | Expand `SELECT *` to only the columns needed |
| 8 | `materialize_cte` | — | Add `MATERIALIZED` to a `WITH` clause |
| 9 | `submit` | — | End the episode and return the final query |

Adding a new action = one entry in `ACTION_REGISTRY` (`sql_optimizer/models.py`). Nothing else changes.

---

## 🎯 Observation, Action, State

Strict typed contracts via Pydantic:

```python
class SQLAction:           # what the agent sends
    action_id: int
    params: Dict[str, Any]

class SQLObservation:      # what the agent gets back
    current_query: str
    observation_vector: List[float]   # featurized plan stats
    legal_actions: List[Dict]         # filtered by available extensions
    explain_plan: Dict
    done: bool
    reward: float

class SQLState:            # full episode metadata (env.state())
    original_query: str
    current_query: str
    baseline_time_ms: float
    current_time_ms: float
    rewrites_applied: List[str]
    step_count: int
    total_reward: float
    improvement_pct: float
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│  Agent (your RL loop)                                │
│   └── SQLOptimizerEnv  ◄── client.py (typed wrapper) │
└─────────────────────┬────────────────────────────────┘
                      │ HTTP (FastAPI / OpenEnv core)
┌─────────────────────▼────────────────────────────────┐
│  Env Server  (sql_optimizer/server/app.py)           │
│   • parses & validates actions                       │
│   • applies rewrite to current query                 │
│   • runs EXPLAIN ANALYZE on Postgres                 │
│   • computes reward + builds next observation        │
└─────────────────────┬────────────────────────────────┘
                      │ psycopg2
┌─────────────────────▼────────────────────────────────┐
│  PostgreSQL ≥ 13  (+ pg_hint_plan, optional)         │
│   schema discovered live from pg_catalog             │
└──────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech stack

- **Python 3.13** · `pyproject.toml` + `uv` for dep mgmt
- **FastAPI** + **uvicorn** — HTTP env server
- **OpenEnv core** — `EnvClient` / `Action` / `Observation` / `State` base classes
- **Pydantic v2** — typed contracts, automatic action validation
- **psycopg2** — Postgres driver
- **PostgreSQL 13+** with optional **pg_hint_plan** extension
- **Docker / docker-compose** — one-command local stack (env + DB)
- **Hugging Face Spaces** — cloud deployment via `openenv push`

---

## 🚀 Quickstart

### Run locally with Docker

```bash
git clone https://github.com/vimalyad/querystride.git
cd querystride
docker compose up -d --build
```

This brings up:
- `sql_optimizer_db` — Postgres with `pg_hint_plan` and a sample schema preloaded
- `sql_optimizer_env` — the OpenEnv server on `http://localhost:8000`

### Use it from Python

Run the client from a Python 3.10+ virtual environment with `python -m pip install -e .`. Export `DATABASE_URL` in the client shell. The **server** opens this connection, so for the sample Compose database use the service name `postgres`, port 5432 and the user, password and database configured in [docker-compose.yml](docker-compose.yml).

Use an isolated database with sample data. The environment executes SQL with `EXPLAIN ANALYZE`. Only send database credentials to a server you trust.

Save this as `example.py` and run `python example.py` with the local server running.

```python
import asyncio
import os
from sql_optimizer import SQLOptimizerEnv, SQLAction


async def main():
    env = SQLOptimizerEnv("http://localhost:8000")
    try:
        result = await env.reset(
            query="SELECT * FROM orders WHERE status = 'pending'",
            db_url=os.environ["DATABASE_URL"],
        )
        print("Baseline (ms)", result.observation.metadata.get("baseline_ms"))
        # Expand SELECT * only if this rewrite is available.
        actions = result.observation.legal_actions
        expand = next((a for a in actions if a["action_id"] == 7), None)
        if expand and not result.done:
            result = await env.step(SQLAction(action_id=7, params=expand["params"]))
            print("Rewritten SQL", result.observation.current_query)
        if not result.done:
            result = await env.step(SQLAction(action_id=9, params={}))
        print("Reported improvement (%)", result.observation.metadata.get("improvement_pct"))
    finally:
        await env.close()


asyncio.run(main())
```

The result can be negative. Compare the plans and returned rows as well as the timings. A faster query may change the result set. See the [sample schema](sample_db_init.sql), [action registry](sql_optimizer/models.py) and [episode loop](inference.py).

---

## ⚙️ Configuration

The client passes the connection URL at reset. Server settings are configured separately.

| Var | Default | Purpose |
|-----|---------|---------|
| `WORKERS` | `4` | uvicorn worker processes |
| `MAX_CONCURRENT_ENVS` | `100` | concurrent sessions per worker |
| `QUERY_TIMEOUT_MS` | `30000` | per-query execution cap |
| `MAX_STEPS` | `10` | max rewrites per episode |
| `DATABASE_URL` | — | Postgres connection string |

---

## 📦 Project layout

```
querystride/
├── openenv.yaml              # env spec (actions, runtime, hardware)
├── docker-compose.yml        # local dev stack (env + db)
├── db.Dockerfile             # Postgres + pg_hint_plan + sample schema
├── sql_optimizer/
│   ├── client.py             # SQLOptimizerEnv (typed client)
│   ├── models.py             # ACTION_REGISTRY + dataclasses
│   ├── db.py                 # schema discovery, EXPLAIN ANALYZE runner
│   └── server/
│       ├── app.py            # FastAPI env server
│       └── Dockerfile
└── pyproject.toml
```

---

## ☁️ Deploy to Hugging Face Spaces

```bash
hf auth login
openenv push --repo-id <your-username>/sql-optimizer-environment
```

Live demo: **[huggingface.co/spaces/ILoveTemples/sql-optimizer-environment](https://huggingface.co/spaces/ILoveTemples/sql-optimizer-environment)**
