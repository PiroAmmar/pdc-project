# Parallel Monte Carlo Simulation: Pi Estimation and Option Pricing (Hybrid MPI + OpenMP)

PDC project, FAST School of Computing
Syed Ammar Ali (23K-0740), Muhammad Sarim Khan Ghouri (23K-0720), Areeb ur Rehman (23K-0682)

## About

Monte Carlo methods estimate a value by averaging a large number of random trials. This project runs two
of them:

- **Pi:** random points in the unit square; the fraction inside the quarter circle gives π ≈ 4 · hits / N.
- **European option:** simulates the stock price at maturity under Geometric Brownian Motion and averages
  the discounted payoff. The result is checked against the Black-Scholes formula (10.4506 for the defaults
  S0 = 100, K = 100, r = 5%, σ = 20%, T = 1).

Every trial is independent, so the work parallelises cleanly at two levels:

- **MPI** splits the N trials into one block per process.
- **OpenMP** splits each process's block across threads, with a `reduction` so threads never share state.
- A single `MPI_Reduce` sums the partial results at rank 0.

Each (rank, thread) pair gets its own non-overlapping random stream (xoshiro256** with jump-ahead), so
results are reproducible, and `seq_mc` matches `hybrid_mc` with 1 process × 1 thread exactly.

```
project/src/mc_common.h          RNG, trial kernels, Black-Scholes, work partitioning
project/src/mc_cli.h             command-line options
project/src/seq_mc.c             sequential baseline
project/src/hybrid_mc.c          MPI + OpenMP version
project/scripts/test.sh          correctness tests
project/scripts/benchmark.sh     scaling experiments -> project/results/results.csv
project/scripts/plot_results.py  graphs and tables   -> project/results/plots/
```

## Setup

Use Linux or WSL (Ubuntu) on Windows.

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3-pandas python3-matplotlib
```

On Windows, open a WSL shell first:

```bash
wsl -d Ubuntu
```

Clone the repository and enter the project folder:

```bash
git clone https://github.com/PiroAmmar/pdc-project.git
cd pdc-project/project
```

Build and test (all commands below run from inside `project/`):

```bash
make
make test
```

## Running simulations

```bash
make seq                      # sequential
make run                      # parallel, 2 processes x 2 threads
make run P=4 T=2 N=1e9        # 4 processes x 2 threads, 1 billion trials
make run MODE=pi              # only Pi (or MODE=option)
```

`P` is the number of MPI processes, `T` the threads per process, `N` the number of trials
(default `1e8`).

To change the option parameters, run the program directly:

```bash
mpirun -np 2 --bind-to none ./bin/hybrid_mc -m option --put --S0 120 --K 100 --sigma 0.3 --T 0.5
```

## Live demo in the browser

```bash
make demo
```

Then open http://localhost:8000 in your browser. The page explains the project, shows how the
estimation works, and runs the real programs with whatever processes, threads and trial count you pick,
showing the speedup against the sequential version. Stop it with ctrl+c.

## Benchmarks and graphs

```bash
make bench N=1e8 REPEATS=1    # quick run
make bench                    # full run
make plots
```

Raw results go to `results/results.csv`. Speedup, efficiency, weak scaling and convergence graphs, plus a
`summary.md` with the tables, go to `results/plots/`.
