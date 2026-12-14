#!/usr/bin/env bash
# Run OpenFriday Jarvis tests inside an isolated Docker container (no host desktop side effects).
#
# Usage:
#   ./scripts/run_tests_in_container.sh            # Run Core Release test suite in Docker
#   ./scripts/run_tests_in_container.sh --all      # Run full test suite (core + legacy) in Docker
#   ./scripts/run_tests_in_container.sh --local    # Run Core Release test suite locally (headless)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-core}"

CORE_TESTS=(
  tests/test_tool_registry_and_mcp.py
  tests/test_verify_v2_benchmark.py
  tests/test_native_prompts.py
  tests/test_role_profiles.py
  tests/test_friday_safety_hardening.py
  tests/test_inference_grammars.py
  tests/test_metrics_and_trajectory.py
  tests/test_guide01_planner_routing.py
  tests/test_subagent_kv_and_state_delta.py
  tests/test_som_visual_loop.py
)

if [[ "$MODE" == "--local" ]]; then
  cd "$ROOT_DIR"
  FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen python3 -m pytest -q "${CORE_TESTS[@]}"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Run with --local for headless local execution." >&2
  exit 1
fi

TARGETS=("${CORE_TESTS[@]}")
if [[ "$MODE" == "--all" ]]; then
  TARGETS=("tests")
fi

# Prefer the existing jarvis-sandbox image if built; otherwise build it cleanly.
IMAGE_TAG="${FRIDAY_TEST_IMAGE:-jarvis-sandbox:latest}"
if ! docker image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
  echo "Building $IMAGE_TAG from docker/Dockerfile.sandbox..."
  docker build -f "$ROOT_DIR/docker/Dockerfile.sandbox" -t "$IMAGE_TAG" "$ROOT_DIR/docker"
fi

docker run --rm \
  -e FRIDAY_HEADLESS=1 \
  -e QT_QPA_PLATFORM=offscreen \
  -v "$ROOT_DIR:/workspace" \
  -w /workspace \
  --entrypoint /opt/sandbox-venv/bin/python \
  "$IMAGE_TAG" \
  -m pytest -q "${TARGETS[@]}"
