#!/usr/bin/env bash
# Download (once) and run Jaeger v2 locally: no Docker needed.
# UI: http://localhost:16686   OTLP/HTTP: http://localhost:4318
set -euo pipefail
VERSION="${JAEGER_VERSION:-2.23.0}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/.jaeger"
BIN="$DIR/jaeger-$VERSION-linux-amd64/jaeger"
if [ ! -x "$BIN" ]; then
  mkdir -p "$DIR"
  echo "Downloading Jaeger $VERSION..."
  curl -sSfL "https://github.com/jaegertracing/jaeger/releases/download/v$VERSION/jaeger-$VERSION-linux-amd64.tar.gz" | tar -xz -C "$DIR"
fi
echo "Jaeger UI: http://localhost:16686"
exec "$BIN"
