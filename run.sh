#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v java >/dev/null 2>&1; then
  echo "Java 17+ is required." >&2
  exit 2
fi
if ! command -v mvn >/dev/null 2>&1; then
  echo "Maven is required: brew install maven" >&2
  exit 2
fi

JAVA_MAJOR="$(java -version 2>&1 | awk -F '[".]' '/version/ {print $2; exit}')"
if [[ -z "$JAVA_MAJOR" || "$JAVA_MAJOR" -lt 17 ]]; then
  echo "Java 17 or newer is required. Found: $(java -version 2>&1 | head -n 1)" >&2
  exit 2
fi

OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
if ! curl -fsS "${OLLAMA_URL%/}/api/version" >/dev/null 2>&1; then
  echo "Ollama is not reachable at ${OLLAMA_URL}." >&2
  echo "Start one Ollama server and set OLLAMA_BASE_URL to its address. Do not start a second server on the same port." >&2
  exit 3
fi

java -version
# Keep Maven itself small; cap the Spring Boot application heap at 2 GiB by default.
MAVEN_OPTS="${MAVEN_OPTS:--Xms128m -Xmx512m}"
APP_JVM_ARGS="${HDT_APP_JVM_ARGS:--Xms256m -Xmx2g -XX:+UseG1GC}"
export MAVEN_OPTS
exec mvn -Dspring-boot.run.jvmArguments="$APP_JVM_ARGS" spring-boot:run
