#!/bin/bash
# Issue #25 S2 launcher: one transient user service for every process of the run.
# 2 GiB without swap, 1,800 s, inputs read-only, no network. No retry.
#   run_s2.sh run         the real games; needs the user's separate approval
#   run_s2.sh rehearse    the synthetic games of scripts.s2_fixture (`build --full`)
#   run_s2.sh verify OUT  recompute a finished run, no fit
# The run sheet in Issue #25 fixes the five values below.
set -euo pipefail
: "${S2_HOME:?work directory: learning/ arena/ lisjong/ venv/}"
: "${S2_WORKER_SHA256:?}" "${S2_LEARNING_REVISION:?}"
: "${S2_SOURCE:?lisjong #399 Pilot directory}" "${S2_OLD:?#1 run directory}"

WORKER="$S2_HOME/learning/target/release/lisjong-learning"
OLD_WORKER="$S2_HOME/old-worker/lisjong-learning"
M0="$S2_OLD/semantic-bc-19/model.c2.txt"
MODULE=scripts.compare_s2
READ_ONLY=(-p ReadOnlyPaths="$S2_HOME/learning" -p ReadOnlyPaths="$S2_HOME/arena"
  -p ReadOnlyPaths="$S2_HOME/lisjong" -p ReadOnlyPaths="$S2_HOME/venv")
case "${1:-}" in
  run)
    OUT="$S2_HOME/out/s2"
    READ_ONLY+=(-p ReadOnlyPaths="$S2_SOURCE" -p ReadOnlyPaths="$S2_OLD")
    ARGS=(run "$S2_SOURCE" "$S2_OLD" "$M0" "$OUT" --worker "$WORKER"
      --worker-sha256 "$S2_WORKER_SHA256" --old-worker "$OLD_WORKER"
      --learning-revision "$S2_LEARNING_REVISION")
    ;;
  rehearse)
    OUT="$S2_HOME/rehearsal/out"
    MODULE=scripts.s2_fixture
    READ_ONLY+=(-p ReadOnlyPaths="$S2_HOME/rehearsal/fixture")
    ARGS=(rehearse "$S2_HOME/rehearsal/fixture" "$OUT" "$WORKER")
    ;;
  verify)
    OUT=""
    READ_ONLY+=(-p ReadOnlyPaths="${2:?output directory}")
    ARGS=(verify "$2" --worker "$WORKER"
      --learning-revision "$S2_LEARNING_REVISION")
    ;;
  *) exit 64 ;;
esac
if [ -n "$OUT" ]; then
  [ ! -e "$OUT" ] || { echo "output exists: no second run" >&2; exit 65; }
  mkdir -p "$(dirname "$OUT")"
fi
echo "$S2_WORKER_SHA256  $WORKER" | sha256sum --check --quiet
exec systemd-run --user --wait --pipe --collect --unit="ll25-s2-$1" \
  -p MemoryMax=2G -p MemorySwapMax=0 -p RuntimeMaxSec=1800 -p TimeoutStopSec=10 \
  -p OOMPolicy=stop -p TasksMax=32 -p PrivateNetwork=yes "${READ_ONLY[@]}" \
  -p WorkingDirectory="$S2_HOME/learning" -E PYTHONDONTWRITEBYTECODE=1 \
  -E PYTHONPATH="$S2_HOME/learning:$S2_HOME/lisjong/src:$S2_HOME/arena/src" \
  "$S2_HOME/venv/bin/python" -B -m "$MODULE" "${ARGS[@]}"
