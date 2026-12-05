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
java -version
exec mvn spring-boot:run
