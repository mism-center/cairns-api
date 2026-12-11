# CAIRNS Recommendation API

A self-contained REST API that turns a plain-language question into
**evidence-grounded computational-tool recommendations**, drawing from **three
sources**:

1. **ToolDB** — the existing computational-tool catalog (bio.tools / NDE records)
2. **BioModels** — systems-biology models from [biomodels.org](https://www.biomodels.org)
3. **MISM_models** — multiscale simulation models from the [MISM platform](https://mism-dev.renci.org)

It packages the CAIRNS agent (Supervisor + Knowledge-Graph + Vector-Search RAG)
behind a single `POST /recommend` endpoint, so **collaborators can run it in
their own server environment** with Docker — no need to touch the original app.

```
question ──► intent ──► supervisor ──► {KG_lookup, QV_lookup}* ──► synthesize ──► grounded answer + evidence
```

---

## Quick start (Docker — recommended)

```bash
cd cairns_api
cp .env.example .env                 # edit if needed (backend, limits…)

# ToolDB catalog. For a quick trial, use the bundled 50-tool demo:
cp examples/tooldb_demo.json data/tooldb.json
# (For the full catalog, set FETCH_TOOLDB=true: the build downloads it from the NIAID Data Ecosystem.)

docker compose up -d                 # starts qdrant + ollama + api

# one-time: pull local models (only if MODEL_BACKEND=ollama)
docker compose exec ollama ollama pull llama3.1:8b
docker compose exec ollama ollama pull nomic-embed-text

# one-time: build the three-source index (ToolDB + BioModels + MISM_models)
docker compose run --rm api bash scripts/build_indexes.sh

# ask a question
curl -s localhost:8000/recommend -H 'Content-Type: application/json' \
  -d '{"question":"Recommend tools for RNA-seq differential expression"}' | jq
```

Interactive docs: **http://localhost:8000/docs**

> **GPU note:** the default backend is local Ollama, which is slow on CPU.
> Either give the `ollama` container a GPU (uncomment the `deploy` block in
> `docker-compose.yml`), **or** switch to a cloud LLM in `.env`
> (`MODEL_BACKEND=openai` + `OPENAI_API_KEY`) — then no GPU is needed.

---

## The API

### `POST /recommend`
```jsonc
// request
{ "question": "tools for single-cell immune cell annotation",
  "chat_history": [],            // optional [[user, assistant], ...] for follow-ups
  "thread_id": null }            // optional

// response
{ "answer": "Here are 3 evidence-backed options ... [tool_id] ...",
  "evidence": [
    { "tool_id": "...", "name": "...", "source": "tooldb|biomodels|MISM_models",
      "score": 3.0, "snippet": "...", "why_matched": ["..."], "url": "...",
      "metadata": { "...": "the complete, unfiltered source record" } }
  ],
  "elapsed_seconds": 12.4 }
```
Every recommended tool is cited and appears in `evidence` with its **source**
(`tooldb`, `biomodels`, or `MISM_models`), so results are auditable. `metadata`
carries the full source record — for BioModels/MISM this includes
`raw_metadata`, the untouched API response, so no field is ever dropped.

### `POST /search`
Keyword search over flat search records (one per indexed resource, from any catalog),
with filters, facet counts, sorting and paging. Backed by a SQLite FTS5 index at
`SEARCH_SQLITE_PATH`.
```jsonc
// request (every field optional)
{ "mode": "keyword",                 // "semantic" is reserved; returns 501 for now
  "query": "chemotaxis",             // null/empty = browse everything
  "filters": { "resource_type": ["model"], "organisms": ["ncbitaxon:562"],
               "mdsc.runnable": [true], "created_at": { "gte": "2026-01-01", "lte": "2026-06-30" } },
  "aggs": { "resource_type": {}, "organisms": { "size": 20 } },
  "sort": { "field": "_score", "order": "desc" },   // _score | name | created_at | updated_at
  "limit": 25, "offset": 0 }

// response
{ "total": 3,
  "results": [ { "record": { "id": "mdsc:…", "name": "viva-munk", "...": "..." }, "score": 7.42, "why_matched": [] } ],
  "aggs": { "organisms": { "buckets": [ { "key": "ncbitaxon:562", "label": "Escherichia coli", "count": 3 } ],
                           "truncated": false } } }
```
- Every word in `query` must match; the last word also matches as a prefix. Punctuation
  and operators are ignored. Searched: `name`, `id`/`alternate_ids`, `short_description`,
  `description`, publication titles, and the labels of every term field.
- Filterable / facetable: `resource_type`, `catalogs`, `format_tags`, `model_scales`,
  `mdsc.runnable`, and the term fields (`organisms`, `topics`, `infectious_agents`,
  `health_conditions`, `biological_processes`, `molecular_entities`, `proteins_genes`,
  `model_class`, `formalism`). Term values are keyed by CURIE when set, otherwise by label.
- Values within one filter are OR'd; different filters are AND'd. A record with no value
  for a field never matches a filter on it. An empty value list is ignored.
- Each facet's counts apply every filter except its own. Values selected in `filters`
  always come back in that facet's buckets. `size` defaults to 10, max 100.
- A record whose `source_repository:source_identifier` equals another record's `id`
  replaces it and inherits its `catalogs`.

**How records get in.** A background thread in the API is the index's only writer. Every
`SEARCH_SYNC_INTERVAL_SECONDS` (default 60) it:
- re-pulls MDSC's search-record feed (`<MDSC_API_URL>/search-records`) and makes it the
  `mdsc` catalog's full set, so publishes, withdrawals and superseded versions show up within
  one interval. A feed whose `ETag` is unchanged is not reloaded. A failed pull keeps the
  previous MDSC records;
- loads any `<catalog>.json` in `SEARCH_RECORDS_DIR` whose file changed since it was last
  loaded. `build_indexes.sh` writes `biomodels.json` and `tooldb.json` there
  (`db_builder/build_search_records.py`).

`GET /health` reports each catalog's sync status under `checks.search_sync`. `GET /ready`, the
pod's readiness probe, returns 503 until the index has finished its first sync (a pass in which
every source synced, or as soon as the index holds any records) and 200 after that. In the
Helm chart the index file sits on node-local scratch (`emptyDir`, `search.indexSizeLimit`) and is
rebuilt on every pod start, since SQLite on the network-backed PVC is several times slower. Ontology terms carry Bioregistry-normalized CURIEs
(e.g. `ncbitaxon:9606`, `go:0019226`, `edam.topic:0622`) where the source gives an IRI.
BioModels GO annotations keep only biological-process terms, looked up in the Gene Ontology
(`go-basic.obo`, downloaded to the data dir by the build and refreshed when 30 days old).

To refresh only the BioModels/ToolDB search records (no MISM fetch, no merge, no re-embedding,
no KG rebuild):
```bash
docker compose run --rm -e SEARCH_ONLY=true api bash scripts/build_indexes.sh
# Helm: --set indexBuild.enabled=true --set indexBuild.searchOnly=true
```
Add `-e FETCH_BIOMODELS=true` and/or `-e FETCH_TOOLDB=true` to re-fetch those sources first.
All of BioModels:
```bash
docker compose run --rm -e BIOMODELS_LIMIT=0 -e FETCH_BIOMODELS=true api bash scripts/build_indexes.sh
# Helm: indexBuild.biomodelsLimit defaults to 0; set indexBuild.fetchBiomodels=true where it is off
```
On AKS, BioModels is reached through the sterling proxy
(`indexBuild.biomodelsBaseUrl` in `values-az.yaml`).

Without the API running (local dev), `db_builder/ingest_search_records.py --catalog <name>
--input <records.json>` loads one catalog's records into the index directly.

### `GET /health`
Reports Qdrant, the LLM backend, the KG index and the keyword-search sync; 503 when degraded.
Informational only — it does not gate traffic.

### `GET /ready`
Readiness probe — 200 once the keyword-search index has finished its first sync, 503 before
that. It does not wait for Qdrant or the KG index: `/recommend` fails until they exist.

### `GET /`
Service metadata.

---

## What each part does

```
cairns_api/
├── app/
│   └── main.py            FastAPI server. Loads the compiled agent graph once,
│                          drives it via a background event loop, exposes
│                          /recommend, /health, /ready, /. ← the API surface.
│
├── cairns/                The agent core (importable package; PYTHONPATH root).
│   │                      Copied from the working CAIRNS app, unchanged except
│   │                      for source-tagging (see below).
│   ├── agents/
│   │   ├── route_agentic_graph.py  Builds the LangGraph state machine
│   │   │                           (intent→supervisor→KG/QV→synthesize).
│   │   ├── supervisor.py           Routes each turn to KG, QV, or FINISH.
│   │   ├── intent_agent_graph.py   Classifies query intent + scope.
│   │   └── utils.py                KG/QV retrieval nodes + synthesize node
│   │                               (merge evidence, RRF rank, LLM select, build answer).
│   ├── chains/
│   │   ├── kg_chain.py             Knowledge-graph retrieval (term match → edges → tools).
│   │   ├── question_lookup_chain.py  Vector (semantic) retrieval over Qdrant.
│   │   └── qvkg_chain.py           Merge + Reciprocal-Rank-Fusion + grounded-answer builder.
│   ├── models/
│   │   ├── factory.py              Picks the LLM/embedding backend (ollama|openai).
│   │   ├── ollama_backend.py       Local Ollama chat + embeddings.
│   │   ├── openai_backend.py       Cloud / OpenAI-compatible chat + embeddings.
│   │   └── agent_state.py          Shared graph state (input, extra, output…).
│   ├── databases/
│   │   ├── sqlite_kg.py            Reads the SQLite knowledge graph (KG source of truth).
│   │   └── qdrant.py               Qdrant vector-store access.
│   ├── search/                     Keyword search (POST /search).
│   │   ├── records.py              The search record and its filterable/facetable fields.
│   │   ├── store.py                SQLite FTS5 index; per-catalog replace + import merging.
│   │   ├── query.py                Request/response contract and query execution.
│   │   ├── api.py                  The /search router.
│   │   ├── sync.py                 Background sync: MDSC poll + search-record files.
│   │   ├── curies.py               IRI → Bioregistry CURIE; CURIE prefix → term field.
│   │   └── sources/                BioModels, ToolDB and MDSC → search records.
│   ├── util/                       Prompt loading, chat-history formatting, helpers.
│   ├── guardrails/input_guard.py   Optional input filtering (off by default).
│   └── config.py                   All settings from environment variables.
│
├── db_builder/            Index-build pipeline (run once to populate the DBs).
│   ├── biomodels_fetch.py     Fetches models from biomodels.org and maps each
│   │                            into the ToolDB record shape, tagged
│   │                            source="biomodels" (keeps the full API
│   │                            response under raw_metadata).
│   ├── mism_fetch.py          Fetches models from the MISM platform and maps
│   │                            each into the ToolDB record shape, tagged
│   │                            source="MISM_models" (keeps the full API
│   │                            response under raw_metadata).
│   ├── merge_sources.py       Combines any number of sources (ToolDB +
│   │                            BioModels + MISM_models, or more later) into
│   │                            one static, source-tagged JSON array.
│   ├── tooldb_prepare_docs.py  Normalizes records → retrieval docs (canonical_text).
│   ├── tooldb_create_embeddings.py  Embeds docs (via the configured backend).
│   ├── qdrant_loader_toodb.py  Loads embeddings into a Qdrant collection (QV index).
│   ├── build_kg_sqlite.py     Builds the SQLite knowledge graph (KG index);
│   │                            stores `source` + full `metadata_json` per tool.
│   ├── tooldb_utils.py        Record→document mapping; preserves `source`
│   │                            and the full record (as `metadata`).
│   ├── build_search_records.py  BioModels + ToolDB → per-catalog search-record
│   │                            files the API's search sync loads.
│   └── ingest_search_records.py  Loads one catalog's search records into the
│                                keyword-search index directly (local dev).
│
├── tests/                    pytest suite (`pip install -r requirements-dev.txt && pytest`).
│
├── scripts/
│   └── build_indexes.sh       Orchestrates the whole build: fetch (opt-in) →
│                              search records → merge (reuses the static combined
│                              catalog by default) → embed → Qdrant → build KG.
│
├── docker/Dockerfile         Image for the API (agent core + FastAPI).
├── docker-compose.yml        api + qdrant + ollama, one command.
├── requirements.txt          Python deps (agent core + FastAPI; no UI deps).
├── .env.example              All configurable settings (copy → .env).
└── data/                     Runtime data (git-ignored): ToolDB json, built
                              indexes, Qdrant storage, Ollama models.
```

---

## The three sources (how it works)

All sources are normalized into the **same schema.org `ComputationalTool`
record shape** and carry a `source` field, so the retrieval layer treats them
uniformly and every evidence card reports where the tool came from.
`merge_sources.py` takes any number of sources (not just these three), so
adding a fourth later is a config change, not a rewrite.

| | ToolDB | BioModels | MISM_models |
|---|--------|-----------|-------------|
| Origin | existing catalog JSON (`data/tooldb.json`) | fetched from biomodels.org | fetched from mism-dev.renci.org |
| Fetched by | (you provide the file) | `db_builder/biomodels_fetch.py` | `db_builder/mism_fetch.py` |
| `source` tag | `tooldb` | `biomodels` | `MISM_models` |
| Built into | same Qdrant collection + same SQLite KG | same Qdrant collection + same SQLite KG | same Qdrant collection + same SQLite KG |

At query time the KG and vector retrievers pull from the combined index; the
`synthesize` step merges, de-duplicates by `tool_id`, ranks with Reciprocal Rank
Fusion, and the LLM selects a grounded subset. Results from all sources are
interleaved and labeled. Every evidence card's `metadata` field carries the
complete, unfiltered source record — for BioModels/MISM this includes
`raw_metadata`, the exact API response, so nothing is lost in the mapping.

Tune the mix in `.env`: `BIOMODELS_LIMIT`, `BIOMODELS_QUERY`, `MISM_LIMIT`,
`MISM_BASE_URL`, `TOOLDB_LIMIT`.

**The combined catalog is static by default.** `build_indexes.sh` writes one
source-tagged snapshot to `data/tools_combined.json` and reuses it on every
subsequent build — it does **not** re-fetch any source over the network unless
asked. `FETCH_BIOMODELS=true` / `FETCH_TOOLDB=true` re-fetch those sources on
every run they are set, and the combined catalog is then re-merged.
`FETCH_MISM=true` re-fetches MISM only when the catalog is re-merged: when it is
missing, with `FORCE_REBUILD_SOURCES=true`, or after a BioModels/ToolDB fetch.
`SEARCH_ONLY=true` stops once the search records are written (no MISM fetch,
merge, embedding or KG rebuild).
```bash
# re-merge from whatever's already in data/*.json (no network calls)
docker compose run --rm -e FORCE_REBUILD_SOURCES=true api bash scripts/build_indexes.sh

# also re-fetch BioModels and/or MISM before merging
docker compose run --rm -e FETCH_BIOMODELS=true -e FETCH_MISM=true -e FORCE_REBUILD_SOURCES=true \
  api bash scripts/build_indexes.sh
```

### What data ships with the repo vs. what you provide

| Data | Included in repo? | How to get it |
|------|-------------------|---------------|
| **BioModels** | not needed | fetched from the public API during the build (opt-in refresh; see above) |
| **MISM_models** | not needed | fetched from the public API during the build (opt-in refresh; see above) |
| **ToolDB — demo (50 tools)** | ✅ yes, `examples/tooldb_demo.json` | just copy it to `data/tooldb.json` — enough to try the API |
| **ToolDB — full catalog** | ❌ no (too large) | `FETCH_TOOLDB=true` downloads the NIAID Data Ecosystem's ComputationalTool records (~34k, from bio.tools) to `TOOLDB_JSON_PATH` (`db_builder/tooldb_fetch.py`) |

Built indexes, `.env`, and the full data are **git-ignored** — the repo carries
code + the small demo dataset only.

---

## Running without Docker (venv)

```bash
cd cairns_api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/cairns"
set -a; source .env; set +a          # or export the vars yourself

# start your own Qdrant + Ollama, then:
bash scripts/build_indexes.sh        # one-time index build
uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir "$PWD"
```

---

## Configuration reference

All via environment (see `.env.example`). Key ones:

| Variable | Meaning |
|----------|---------|
| `MODEL_BACKEND` | `ollama` (local, needs GPU) or `openai` (cloud, needs key) |
| `OLLAMA_BASE_URL` / `OLLAMA_CHAT_MODEL` / `OLLAMA_EMBED_MODEL` | local backend |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_CHAT_MODEL` / `OPENAI_EMBED_MODEL` | cloud backend |
| `QDRANT_URL` / `TOOLDB_QDRANT_COLLECTION` | vector store |
| `KG_SQLITE_PATH` | knowledge-graph file |
| `SEARCH_SQLITE_PATH` | keyword-search index file |
| `SEARCH_RECORDS_DIR` | per-catalog search-record files the API loads when they change |
| `SEARCH_SYNC_INTERVAL_SECONDS` | how often the API re-pulls MDSC and checks `SEARCH_RECORDS_DIR` (default 60) |
| `MDSC_API_URL` | MDSC API base whose `/search-records` feed is polled, e.g. `https://host/api/v1` (empty disables) |
| `TOOLDB_JSON_PATH` | input ToolDB catalog |
| `TOOLDB_LIMIT` / `BIOMODELS_LIMIT` / `BIOMODELS_QUERY` / `FETCH_BIOMODELS` | ToolDB/BioModels index build inputs |
| `MISM_LIMIT` / `MISM_BASE_URL` / `FETCH_MISM` | MISM_models index build inputs |
| `FORCE_REBUILD_SOURCES` | force a re-merge of the static combined catalog (see above) |
| `ROOT_PATH` | subpath the API is served under behind a gateway (e.g. `/cairns`); empty = domain root |

---

## Kubernetes (Helm)

Deploys the API as a **subpath of the model-discovery gateway**, so it can back
LLM/NLP search from the same host.

```bash
helm upgrade --install cairns ./helm/cairns-api -n model-discovery \
  --set image.repository=containers.renci.org/cairns/cairns-api \
  --set image.tag=1.0.0 \
  --set ingress.host=models.example.org \
  --set ingress.path=/cairns \
  --set vectorStore.url=http://qdrant:6333 \
  --set llm.backend=openai \
  --set llm.openai.baseUrl=https://vllm.apps.renci.org/v1 \
  --set llm.openai.existingSecret=cairns-llm
```

Served at `https://models.example.org/cairns/` (docs at `/cairns/docs`).

**How the subpath works:** the ingress rule is a plain `Prefix` match with **no**
`rewrite-target`. The chart sets `ROOT_PATH` to the ingress path and FastAPI's
`root_path` strips it internally, so the OpenAPI schema and `/docs` emit correct
absolute URLs. Adding a rewrite annotation breaks that — don't.

**First run — build the index.** Pods become Ready once the keyword-search index
has finished its first sync (`/ready`), whether or not the Qdrant collection and
KG sqlite exist yet; until they do, `/recommend` fails and `/health` returns 503:

```bash
# 1) put the ToolDB catalog on the PVC (e.g. kubectl cp into a running pod) at /data/tooldb.json
# 2) run the one-off build Job
helm upgrade cairns ./helm/cairns-api -n model-discovery --set indexBuild.enabled=true
kubectl -n model-discovery logs -f job/cairns-cairns-api-build-index-<revision>
# 3) turn it back off so later upgrades don't rebuild
helm upgrade cairns ./helm/cairns-api -n model-discovery --set indexBuild.enabled=false
```

| Value | Default | Meaning |
|-------|---------|---------|
| `ingress.path` | `/cairns` | subpath mount; also drives `ROOT_PATH` |
| `rootPath` | `""` | override `ROOT_PATH` if it differs from the ingress path |
| `vectorStore.url` / `vectorStore.collection` | `http://qdrant:6333` / `tooldb_tools` | external vector store (used when `qdrant.enabled=false`) |
| `qdrant.enabled` | `false` | deploy Qdrant with the release via the `qdrant/qdrant` subchart |
| `llm.backend` | `openai` | `openai` (incl. vLLM) or `ollama` |
| `llm.openai.existingSecret` | `""` | Secret holding `OPENAI_API_KEY` (preferred over inline) |
| `persistence.*` | `10Gi`, RWO | PVC for the KG sqlite + build artifacts |
| `indexBuild.enabled` | `false` | run the one-off ToolDB+BioModels index build Job |
| `indexBuild.searchOnly` | `"false"` | only write keyword-search records; skip embedding + KG |
| `indexBuild.biomodelsBaseUrl` | `""` | BioModels API base (a proxy); empty = www.biomodels.org |
| `search.syncIntervalSeconds` | `60` | keyword-search sync interval |
| `search.mdsc.apiUrl` | mism-dev API | MDSC poll source (empty disables) |

### Qdrant: bundled or external

Qdrant ships as an optional subchart (`qdrant/qdrant` 1.19.0, condition `qdrant.enabled`):

```bash
# bundled — QDRANT_URL is derived from the subchart Service (http://<release>-qdrant:6333)
helm upgrade --install cairns ./helm/cairns-api -n model-discovery \
  --set qdrant.enabled=true --set qdrant.persistence.size=20Gi

# external (default) — point at what the cluster already runs
helm upgrade --install cairns ./helm/cairns-api -n model-discovery \
  --set vectorStore.url=http://qdrant.infra:6333
```

Everything under `qdrant:` except `enabled` is passed straight to the subchart.

> **Keep the versions aligned.** `qdrant-client` (requirements.txt) and the Qdrant
> server must share a major version and stay within one minor, or the client logs
> `... is incompatible with server version ...`. Currently both are **1.19**
> (subchart `qdrant/qdrant` 1.19.0 → server v1.19.0). Bump them together.

Ollama is **not** bundled — the LLM backend is always external (vLLM, cloud, or a
shared Ollama), so `llm.backend=ollama` just points at `llm.ollama.baseUrl`.

Subchart tarballs are gitignored; fetch them before a first install or lint:

```bash
helm dependency build helm/cairns-api    # uses Chart.lock
```

Smoke-check the chart after edits:

```bash
bash scripts/helm_check.sh
```

---

## Notes for collaborators

- **Offline / no internet on the build host?** `FETCH_BIOMODELS` and
  `FETCH_MISM` already default to `false` — the build reuses whatever's in
  `data/biomodels.json` / `data/mism_models.json` (produced elsewhere by
  `biomodels_fetch.py` / `mism_fetch.py`) and merges all three sources.
- **No GPU?** Set `MODEL_BACKEND=openai` in `.env` — the API then needs only an
  API key, not a GPU.
- The index build is a **one-time** step; after that just keep the `api`
  container running. Rebuild only when you change the sources or limits.
