#!/usr/bin/env bash
# Template runner: the contract a task command must keep so that a kill at any
# moment costs at most the work since the last checkpoint.
#
#   * idempotent: finished outputs present -> exit 0 at once
#   * resumes: a checkpoint present -> continue from it, never from zero
#   * checkpoints often (every epoch / every shard) and writes them atomically
#     (tmp file + mv), so a kill mid-write leaves the previous one intact
#   * SIGTERM: may simply die (the worker releases the task, nothing is
#     counted against it); if it can, flush a checkpoint first and exit 130
#   * exit codes: 0 done | 130 stopped on request | 75 transient, retry
#     elsewhere without counting an attempt | anything else = real failure
#
# gpufarm exports GPUFARM_TASK, GPUFARM_WORKER, GPUFARM_QUEUE and
# CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER=PCI_BUS_ID.
set -uo pipefail
TASK=${1:?usage: run_task.sh <task> [flags...]}; shift
RUN=$HOME/runs/$TASK
mkdir -p "$RUN"

[[ -f $RUN/DONE ]] && { echo "already done"; exit 0; }

RESUME=()
[[ -f $RUN/last-state.pt ]] && RESUME=(--resume "$RUN/last-state.pt")

trap 'echo "SIGTERM: stopping at the next checkpoint"; kill -TERM "$child" 2>/dev/null; wait "$child"; exit 130' TERM
python train.py --task "$TASK" --out "$RUN" "${RESUME[@]}" "$@" &
child=$!
wait "$child"
rc=$?
[[ $rc -eq 0 ]] && touch "$RUN/DONE"
exit $rc
