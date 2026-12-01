#!/usr/bin/env bash
set -euo pipefail

docker info >/dev/null 2>&1 || {
    echo "Docker daemon is not available in the current Docker context" >&2
    exit 1
}
echo "ErgoGuard will be available at http://localhost:8000"
docker compose up --build --remove-orphans
