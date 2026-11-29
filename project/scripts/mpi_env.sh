#!/usr/bin/env bash

MPIRUN=${MPIRUN:-mpirun}

if [ -z "${MPIRUN_FLAGS+x}" ]; then
    if $MPIRUN --version 2>&1 | grep -qi "hydra\|mpich\|intel"; then
        MPIRUN_FLAGS="-bind-to none"
    else
        MPIRUN_FLAGS="--bind-to none --oversubscribe"
    fi
fi

run_hybrid() {
    local P=$1 T=$2; shift 2
    OMP_NUM_THREADS=$T OMP_PROC_BIND=false \
        $MPIRUN $MPIRUN_FLAGS -np "$P" ./bin/hybrid_mc -t "$T" "$@"
}
