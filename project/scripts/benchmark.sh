#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
source scripts/mpi_env.sh

CORES=$(nproc 2>/dev/null || echo 4)
N=${N:-2e9}
MODES=${MODES:-"pi option"}
PROCS=${PROCS:-"1 2 4"}
THREADS=${THREADS:-"1 2 4"}
MAX_WORKERS=${MAX_WORKERS:-$CORES}
REPEATS=${REPEATS:-3}
WEAK_N_PER_WORKER=${WEAK_N_PER_WORKER:-2.5e8}
WEAK_THREADS=${WEAK_THREADS:-2}
SIZES=${SIZES:-"1e4 1e5 1e6 1e7 1e8 1e9"}

OUT=${OUT:-results/results.csv}
mkdir -p "$(dirname "$OUT")"
echo "experiment,repeat,program,mode,procs,threads,trials,time_s,estimate,reference,abs_error,std_error" > "$OUT"

log() { echo "$*" >&2; }
rec() { local exp=$1 rep=$2; shift 2; local row; row=$("$@" | tail -n1); echo "$exp,$rep,$row" >> "$OUT"; }

for mode in $MODES; do
    log "$mode seq"
    for r in $(seq 1 "$REPEATS"); do rec seq "$r" ./bin/seq_mc -m "$mode" -n "$N" -c; done

    for P in $PROCS; do
        for T in $THREADS; do
            [ $((P * T)) -le "$MAX_WORKERS" ] || continue
            log "$mode strong ${P}x${T}"
            for r in $(seq 1 "$REPEATS"); do rec strong "$r" run_hybrid "$P" "$T" -m "$mode" -n "$N" -c; done
        done
    done

    log "$mode weak 1x1"
    for r in $(seq 1 "$REPEATS"); do rec weak "$r" run_hybrid 1 1 -m "$mode" -n "$WEAK_N_PER_WORKER" -c; done
    for P in $PROCS; do
        W=$((P * WEAK_THREADS))
        [ "$W" -le "$MAX_WORKERS" ] || continue
        NW=$(awk -v a="$WEAK_N_PER_WORKER" -v w="$W" 'BEGIN{printf "%.0f", a*w}')
        log "$mode weak ${P}x${WEAK_THREADS}"
        for r in $(seq 1 "$REPEATS"); do rec weak "$r" run_hybrid "$P" "$WEAK_THREADS" -m "$mode" -n "$NW" -c; done
    done

    BP=1; BT=1
    for P in $PROCS; do for T in $THREADS; do
        if [ $((P * T)) -le "$MAX_WORKERS" ] && [ $((P * T)) -gt $((BP * BT)) ]; then BP=$P; BT=$T; fi
    done; done
    for S in $SIZES; do
        log "$mode size $S"
        rec size 1 ./bin/seq_mc -m "$mode" -n "$S" -c
        rec size 1 run_hybrid "$BP" "$BT" -m "$mode" -n "$S" -c
    done
done
