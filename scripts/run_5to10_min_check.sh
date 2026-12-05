#!/usr/bin/env bash
# Full 500-question retrieval audit + stratified end-to-end LLM check.
# The LLM check samples 2 questions from each of the six categories and uses
# Recent Window, BM25, Dense RAG, and Hybrid Temporal RAG. Summary is excluded
# because the pilot measured a very high per-question summarization cost.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BASE_URL="${HDT_BASE_URL:-http://localhost:8080}"
PER_TYPE="${HDT_QUICK_PER_TYPE:-2}"
SEED="${HDT_QUICK_SEED:-20261205}"

if [[ ! -s data/longmemeval_s_cleaned.json ]]; then
  echo "Dataset is missing: $ROOT/data/longmemeval_s_cleaned.json" >&2
  echo "Run ./download_dataset.sh first." >&2
  exit 2
fi

if ! curl -fsS "$BASE_URL/api/health" >/tmp/hdt-health.json; then
  echo "Spring Boot is not reachable at $BASE_URL." >&2
  echo "Start the app in another Terminal with: HDT_NUM_CTX=8192 ./run.sh" >&2
  exit 2
fi

if ! python3 - <<'PYHEALTH'
import json
x=json.load(open("/tmp/hdt-health.json"))
o=x.get("ollama", {})
if not o.get("reachable") or not o.get("chatModelInstalled") or not o.get("embeddingModelInstalled"):
    print("Ollama/model preflight failed:", o)
    raise SystemExit(1)
PYHEALTH
then
  echo "Check Ollama with: ollama ps" >&2
  exit 2
fi

if ! curl -fsS "$BASE_URL/api/benchmark/status" >/tmp/hdt-status.json; then
  echo "Cannot read benchmark status from $BASE_URL." >&2
  exit 2
fi

RUNNING="$(python3 -c 'import json; print(str(json.load(open("/tmp/hdt-status.json")).get("running", False)).lower())')"
if [[ "$RUNNING" == "true" ]]; then
  echo "A benchmark is already running. Check: curl -s $BASE_URL/api/benchmark/status | python3 -m json.tool" >&2
  exit 3
fi

wait_for_job() {
  local title="$1"
  echo
  echo "=== $title ==="
  while true; do
    local body running state
    body="$(curl -fsS "$BASE_URL/api/benchmark/status")"
    running="$(printf '%s' "$body" | python3 -c 'import json,sys; print(str(json.load(sys.stdin).get("running", False)).lower())')"
    state="$(printf '%s' "$body" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("jobStatus", "unknown"))')"
    printf '%s' "$body" | python3 -c '
import json,sys
x=json.load(sys.stdin)
t=x.get("jobType", "")
if t == "full-dataset-retrieval-audit":
    p=x.get("retrievalAudit", {})
    print("Progress:", p.get("status", ""))
else:
    p=x.get("benchmark", {})
    print("Progress:", p.get("status", ""), "|", p.get("progressPercent", 0), "%")
if x.get("lastError"):
    print("Error:", x["lastError"])
'
    if [[ "$running" != "true" ]]; then
      if [[ "$state" != "Completed" ]]; then
        printf '%s\n' "$body" | python3 -m json.tool
        echo "Job did not complete successfully: $state" >&2
        return 1
      fi
      printf '%s\n' "$body" | python3 -c 'import json,sys; print("RESULT FILES:"); print(json.dumps(json.load(sys.stdin).get("lastResult", {}), ensure_ascii=False, indent=2))'
      return 0
    fi
    sleep 5
  done
}

start_job() {
  local endpoint="$1"
  local label="$2"
  echo
  echo "Submitting: $label"
  curl -fsS -X POST "$BASE_URL$endpoint" | python3 -m json.tool
  wait_for_job "$label"
}

start_job "/api/benchmark/retrieval-audit" "Full retrieval audit: all 500 questions × Recent Window/BM25"
start_job "/api/benchmark/quick?perType=$PER_TYPE&seed=$SEED" "Stratified LLM check: $PER_TYPE questions per category × four strategies"

echo
echo "Research check completed. Inspect the results/ directory."
