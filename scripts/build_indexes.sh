#!/usr/bin/env bash
# Build the multi-source index (ToolDB + BioModels + MISM_models) → search
# records + Qdrant + SQLite KG.
#
#   1) fetch BioModels / ToolDB            (network; only with FETCH_BIOMODELS / FETCH_TOOLDB=true)
#   2) search records (BioModels, ToolDB)  → data/search_records, loaded by the API
#      (SEARCH_ONLY=true stops here: no MISM fetch, merge, embedding or KG rebuild)
#   3) fetch MISM + merge all sources      → one static JSON array (source-tagged)
#   4) prepare docs → embeddings → Qdrant  (QV index, from the combined catalog)
#   5) build SQLite knowledge graph        (KG index, from the combined catalog)
#
# Nothing is fetched by default; the per-source files on disk are used as they are.
#   FETCH_BIOMODELS=true   re-fetch data/biomodels.json            (every run)
#   FETCH_TOOLDB=true      re-download TOOLDB_JSON_PATH from NDE   (every run)
#   FETCH_MISM=true        re-fetch data/mism_models.json          (only when step 3 re-merges)
#
# Step 3 re-merges data/tools_combined.json when it is missing, when
# FORCE_REBUILD_SOURCES=true, or when step 1 fetched anything; otherwise the
# existing combined catalog is reused as-is and MISM is not fetched.
#   FORCE_REBUILD_SOURCES=true bash scripts/build_indexes.sh                  # re-merge existing files
#   FETCH_MISM=true FORCE_REBUILD_SOURCES=true bash scripts/build_indexes.sh  # + re-fetch MISM
#   SEARCH_ONLY=true FETCH_BIOMODELS=true bash scripts/build_indexes.sh       # refresh search records only
#
# Env (see .env.example): DATA_DIR, TOOLDB_JSON_PATH, BIOMODELS_LIMIT, TOOLDB_LIMIT,
# MISM_LIMIT, MISM_BASE_URL, QDRANT_URL, MODEL_BACKEND, OLLAMA_*/OPENAI_*,
# KG_SQLITE_PATH, collection name.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE/cairns:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

# DATA_DIR wins (k8s points it at the PVC); otherwise prefer the docker-compose
# bind mount (./data:/data) so every file this script writes persists on the
# host; fall back to a local ./data for venv/bare-metal runs without /data.
if [ -n "${DATA_DIR:-}" ]; then
  DATA="${DATA_DIR%/}"
elif [ -d /data ]; then
  DATA="/data"
else
  DATA="$HERE/data"
fi
mkdir -p "$DATA" "$(dirname "${KG_SQLITE_PATH:-$DATA/tooldb_kg.sqlite}")"

: "${TOOLDB_JSON_PATH:?Set TOOLDB_JSON_PATH to the ToolDB catalog JSON}"
BIOMODELS_LIMIT="${BIOMODELS_LIMIT:-200}"
BIOMODELS_QUERY="${BIOMODELS_QUERY:-*}"
MISM_LIMIT="${MISM_LIMIT:-1000}"
MISM_BASE_URL="${MISM_BASE_URL:-https://mism-dev.renci.org/api/v1}"
TOOLDB_LIMIT="${TOOLDB_LIMIT:-300}"
COMBINED="${TOOLS_COMBINED_PATH:-$DATA/tools_combined.json}"
PREP="${TOOLDB_PREPARED_DOCS_PATH:-$DATA/tools_docs.jsonl}"
EMB="${TOOLDB_EMBEDDED_DOCS_PATH:-$DATA/tools_docs_with_embeddings.jsonl}"
KG="${KG_SQLITE_PATH:-$DATA/tooldb_kg.sqlite}"
COLLECTION="${TOOLDB_QDRANT_COLLECTION:-${QDRANT_COLLECTION_NAME:-tooldb_tools}}"
SEARCH_RECORDS="${SEARCH_RECORDS_DIR:-$DATA/search_records}"

FETCHED=false

# 1) BioModels (skip with FETCH_BIOMODELS=false — default, reuse existing data/biomodels.json)
if [[ "${FETCH_BIOMODELS:-false}" == "true" ]]; then
  echo "[1/5] fetching BioModels (query='$BIOMODELS_QUERY' limit=$BIOMODELS_LIMIT)"
  "$PY" db_builder/biomodels_fetch.py \
    --output "$DATA/biomodels.json" --query "$BIOMODELS_QUERY" --limit "$BIOMODELS_LIMIT"
  FETCHED=true
else
  echo "[1/5] skipping BioModels fetch (FETCH_BIOMODELS=false); reusing $DATA/biomodels.json if present"
fi

# 1a) ToolDB from the NIAID Data Ecosystem (skip with FETCH_TOOLDB=false — default, use TOOLDB_JSON_PATH as is)
if [[ "${FETCH_TOOLDB:-false}" == "true" ]]; then
  echo "[1/5] fetching ToolDB (NIAID Data Ecosystem ComputationalTool records) → $TOOLDB_JSON_PATH"
  "$PY" db_builder/tooldb_fetch.py --output "$TOOLDB_JSON_PATH"
  FETCHED=true
else
  echo "[1/5] skipping ToolDB fetch (FETCH_TOOLDB=false); using $TOOLDB_JSON_PATH"
fi

# 2) keyword search: per-catalog search records (MDSC is synced live by the API)
echo "[2/5] writing search records → $SEARCH_RECORDS"
"$PY" db_builder/build_search_records.py \
  --biomodels "$DATA/biomodels.json" --go-obo "$DATA/go-basic.obo" \
  --tooldb "$TOOLDB_JSON_PATH" --tooldb-limit "$TOOLDB_LIMIT" \
  --output-dir "$SEARCH_RECORDS"

if [[ "${SEARCH_ONLY:-false}" == "true" ]]; then
  echo "[done] SEARCH_ONLY=true: search records written; MISM fetch, merge, QV and KG skipped"
  exit 0
fi

if [[ -f "$COMBINED" && "${FORCE_REBUILD_SOURCES:-false}" != "true" && "$FETCHED" != "true" ]]; then
  echo "[3/5] using existing static combined catalog (unchanged): $COMBINED"
  echo "      (set FORCE_REBUILD_SOURCES=true to re-merge; FETCH_MISM only applies to a re-merge)"
else
  # 3) MISM_models (skip with FETCH_MISM=false — default, reuse existing data/mism_models.json)
  if [[ "${FETCH_MISM:-false}" == "true" ]]; then
    echo "[3/5] fetching MISM_models (base_url=$MISM_BASE_URL limit=$MISM_LIMIT)"
    "$PY" db_builder/mism_fetch.py \
      --output "$DATA/mism_models.json" --base-url "$MISM_BASE_URL" --limit "$MISM_LIMIT"
  else
    echo "[3/5] skipping MISM fetch (FETCH_MISM=false); reusing $DATA/mism_models.json if present"
  fi

  # 3a) merge all sources into one static, source-tagged JSON array
  echo "[3/5] merging sources (tooldb + biomodels + MISM_models) → $COMBINED"
  "$PY" db_builder/merge_sources.py \
    --tooldb "$TOOLDB_JSON_PATH" \
    --biomodels "$DATA/biomodels.json" \
    --source "MISM_models=$DATA/mism_models.json" \
    --output "$COMBINED" \
    --tooldb-limit "$TOOLDB_LIMIT"
fi

# 4) QV: prepare → embed → load Qdrant
echo "[4/5] building QV index (embeddings → Qdrant '$COLLECTION')"
"$PY" db_builder/tooldb_prepare_docs.py --input "$COMBINED" --output "$PREP" --limit 0
"$PY" db_builder/tooldb_create_embeddings.py --input "$PREP" --output "$EMB"
"$PY" db_builder/qdrant_loader_toodb.py \
  --input "$EMB" --qdrant-url "${QDRANT_URL:-http://127.0.0.1:6333}" \
  --collection "$COLLECTION" --recreate

# 5) KG: build SQLite graph from the combined (source-tagged) records
echo "[5/5] building KG index (SQLite → $KG)"
"$PY" db_builder/build_kg_sqlite.py --input "$COMBINED" --output "$KG" --limit 0 --clear

echo "[done] multi-source index built. QV collection='$COLLECTION'  KG='$KG'  combined='$COMBINED'"
