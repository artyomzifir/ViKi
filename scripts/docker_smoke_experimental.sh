#!/usr/bin/env bash
# docker_smoke_experimental.sh — load-check the isolated MuJoCo image.
#
# Only imports and version prints: it does not simulate a scene or evaluate a
# policy. `test-experiments` runs the experiments unit tests on the same image.
set -euo pipefail
cd "$(dirname "$0")/.."

exec docker compose --profile experimental run --rm -T sim
