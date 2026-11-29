# PDC Fundamentals Behind This Project

This guide explains the Parallel & Distributed Computing concepts the project uses, and points to
where each one appears in the code. The last section has likely viva questions.

---

## 1. Why parallelise this problem at all?

A Monte Carlo estimate has error ∝ **σ/√N**. To get **one more correct digit you need 100× more
trials**. Billions of trials are needed for good precision, and every trial is independent of every
other trial. So the problem has a huge amount of work and no dependencies between pieces of it,
which makes it an ideal fit for parallel computing.

Such a problem is called **embarrassingly parallel**: workers never need to talk to each other
during the computation. They communicate exactly **once**, at the end, to add up their results.

---

## 2. Parallel architectures and programming models

| Concept | Meaning | In this project |
|---|---|---|
| **Flynn's taxonomy** | SISD, SIMD, MISD, **MIMD** | Cores running independent instruction streams = MIMD |
| **SPMD** (Single Program, Multiple Data) | Every process runs the same program on different data, branching on its ID | `mpirun -np P ./hybrid_mc` starts P copies; each uses its `rank` to pick its block |
| **Shared memory** | All threads see the same address space; communicate by reading/writing memory | OpenMP threads inside one process |
| **Distributed memory** | Each process has private memory; communicate by **message passing** | MPI processes (may be on different machines) |
| **Hybrid** | Message passing *between* nodes, shared memory *within* a node | MPI + OpenMP |

### Why hybrid instead of pure MPI?
A modern cluster is a set of **multi-core nodes**. Hybrid matches that hardware:
- **MPI** distributes work between nodes, where shared memory is impossible.
- **OpenMP** uses the cores inside a node without the cost of extra processes. Threads are lighter
  than processes: less memory and no message copies.
- **Fewer MPI ranks** means fewer messages and a cheaper reduction tree (log₂ P steps).

In our problem communication is tiny, so pure MPI and hybrid perform about the same on one machine.
The `*_strong_times.png` plot lets you compare 4×1 vs 2×2 vs 1×4 directly. That result is itself
a valid finding for the report: **hybrid pays off when communication or memory per rank matters.**

---

## 3. Designing the parallel algorithm: Foster's PCAM methodology

| Step | Question | Our answer |
|---|---|---|
| **P**artitioning | How is the work split into tasks? | **Data (domain) decomposition**: each trial is a primitive task (N tasks) |
| **C**ommunication | What do tasks exchange? | Nothing during computation; one global **sum reduction** at the end |
| **A**gglomeration | How are tasks grouped to cut overhead? | Trials grouped into **contiguous blocks**: N/P per process, then N/(P·T) per thread |
| **M**apping | Which processor runs which group? | Block *r* → MPI rank *r*; sub-block → OpenMP thread (static schedule) |

### Block partitioning (`block_range()` in `mc_common.h`)
For N items over P workers, the first `N mod P` workers get one extra item:

```
count(r) = ⌊N/P⌋ + (r < N mod P ? 1 : 0)
start(r) = r·⌊N/P⌋ + min(r, N mod P)
```

Block sizes therefore differ by at most 1, so the load is **balanced**. Every trial is assigned
exactly once (`make test` checks this with N = 1,000,003 and P = 3).

---

## 4. MPI concepts used

| Call | Purpose |
|---|---|
| `MPI_Init_thread(..., MPI_THREAD_FUNNELED, &provided)` | Start MPI and declare the **thread-support level** we need |
| `MPI_Comm_rank / MPI_Comm_size` | Who am I (0…P−1), how many processes are there |
| `MPI_Barrier` | Synchronise all ranks so timing starts together |
| `MPI_Wtime` | Wall-clock timer |
| `MPI_Reduce(..., MPI_SUM, root 0)` | Combine partial hits / payoff sums at rank 0 |
| `MPI_Reduce(..., MPI_MAX / MPI_MIN)` | Slowest/fastest rank time, used to measure load imbalance |
| `MPI_Gather` | Collect host names and thread counts for the layout printout |
| `MPI_Finalize` | Shut down |

### Thread-support levels
| Level | Meaning |
|---|---|
| `MPI_THREAD_SINGLE` | Only one thread exists |
| **`MPI_THREAD_FUNNELED`** | Many threads, but **only the master thread calls MPI**, which is our case |
| `MPI_THREAD_SERIALIZED` | Any thread may call MPI, but only one at a time |
| `MPI_THREAD_MULTIPLE` | Any thread, any time (slowest, most locking inside MPI) |

All our MPI calls are **outside** the `omp parallel` regions, so FUNNELED is enough. Asking for
more than you need can slow the MPI library down.

### Collective communication: why `MPI_Reduce` and not a loop of `MPI_Send/Recv`?
A naive gather-and-add at rank 0 takes **P−1 sequential receives: O(P)**. `MPI_Reduce` uses a
**tree** (binomial or recursive halving), so the time is **O(log P)** steps, and vendors optimise it
for the network. We reduce `{sum, sumsq}` as **one 2-element message**, which halves the latency
compared with two calls.

`MPI_Reduce` puts the result on the root only. **`MPI_Allreduce`** gives it to every rank, which you'd
use if all ranks needed the answer (for example, to decide whether to keep iterating).

---

## 5. OpenMP concepts used

```c
#pragma omp parallel reduction(+:hits)      // fork a team of T threads
{
    rng_t rng;                              // declared inside, so PRIVATE to each thread
    rng_stream(&rng, seed, rank, omp_get_thread_num());
    #pragma omp for schedule(static)        // work-sharing: split the loop iterations
    for (long long i = 0; i < n; i++)
        hits += pi_trial(&rng);             // each thread adds to ITS OWN copy of hits
}                                           // join: private copies are summed into hits
```

| Concept | Explanation |
|---|---|
| **Fork-join model** | Master thread forks a team at `parallel` and joins it at the end of the region |
| **Work-sharing** | `omp for` divides loop iterations among threads |
| **Data-sharing** | Variables declared outside are *shared*; inside are *private*. The RNG **must** be private |
| **`reduction(+:x)`** | Each thread gets a private `x` initialised to 0; at the join, the copies are combined with `+` |
| **`schedule(static)`** | Iterations split into equal contiguous chunks once, with no runtime overhead. Right when **every iteration costs the same** |
| `schedule(dynamic/guided)` | Threads grab chunks at run time. Useful for **irregular** work, but adds overhead we don't need |
| **Implicit barrier** | Threads wait for each other at the end of `omp for` / `parallel` |

### Race conditions: what goes wrong without `reduction`
If `hits` were shared and every thread did `hits++`, that is really *read → add → write*. Two threads
can read the same old value, and one increment is **lost**, giving a wrong π. The fixes, from worst
to best:

| Fix | Cost |
|---|---|
| `#pragma omp critical` | Lock around every increment; effectively serial, often slower than 1 thread |
| `#pragma omp atomic` | Hardware atomic per increment, but the cache line bounces between cores |
| Per-thread array `hits[tid]++` | Correct, but **false sharing**: neighbouring counters share a 64-byte cache line, so cores keep invalidating each other's cache |
| **`reduction`** (what we use) | Private register/stack variable per thread, combined **once** at the end |

---

## 6. Parallel random number generation (a classic pitfall)

Problems with the naive approaches:
- **`rand()`** has one hidden global state. It is not thread-safe (data race) and/or serialised
  by an internal lock, which kills speedup.
- **The same seed on every worker** makes every worker generate **identical** samples. P workers
  then do the work of 1, and the error doesn't shrink.
- **`seed = base + rank`** usually works, but there is no guarantee that the streams don't overlap or correlate.

**Our solution: block splitting with jump-ahead** (`rng_stream()` in `mc_common.h`).
xoshiro256** has period 2²⁵⁶ − 1 and provides `jump()` (skip 2¹²⁸ numbers) and `long_jump()`
(skip 2¹⁹²). Rank *r* calls `long_jump()` *r* times, and thread *t* then calls `jump()` *t* times:

```
|<---- rank 0: 2^192 numbers ---->|<---- rank 1 ---->| ...
|t0: 2^128|t1: 2^128|t2| ...      |t0|t1| ...
```

The streams are **mathematically guaranteed not to overlap**, the generator is fast (a few ns per
number), and results are **reproducible** for a given seed, P and T.
(Another textbook alternative is **leapfrog**: worker *k* takes numbers k, k+W, k+2W, …)

---

## 7. Performance metrics and laws

Let p = number of workers (P × T), T₁ = sequential time, Tₚ = parallel time.

| Metric | Formula | Ideal |
|---|---|---|
| **Speedup** | S(p) = T₁ / Tₚ | p (linear) |
| **Efficiency** | E(p) = S(p) / p | 100% |
| **Cost** | C(p) = p · Tₚ | equals T₁ (a "cost-optimal" algorithm) |
| **Karp-Flatt serial fraction** | e = (1/S − 1/p) / (1 − 1/p) | constant and small. If e **grows with p**, overhead (not serial code) is the limit |

### Amdahl's law (strong scaling: fixed problem size)
If a fraction *f* of the run is inherently serial:

  **S(p) = 1 / ( f + (1 − f)/p )**, so S(p) ≤ 1/f however many cores you add.

Our serial part is tiny: argument parsing, RNG jump-ahead (~microseconds), one reduction and one
division. So *f* is very small and we get **near-linear speedup**.

### Gustafson's law (weak scaling: problem grows with p)
  **S(p) = p − f·(p − 1)**
With more processors we solve a **bigger** problem (more trials, so more accuracy) in the same time.
That is how Monte Carlo is used in practice.

### Strong vs weak scaling
| | Strong scaling | Weak scaling |
|---|---|---|
| Problem size | fixed N | N/p fixed (N grows with p) |
| Question | "How much faster?" | "How much bigger in the same time?" |
| Ideal | time ∝ 1/p | time constant |
| Law | Amdahl | Gustafson |
| Our experiment | `strong` | `weak` |

### Why real speedup is below ideal (sources of overhead)
1. **Thread/process start-up**: forking the OpenMP team, launching MPI ranks.
2. **Communication**: MPI_Reduce latency (microseconds here).
3. **Synchronisation**: barriers; the slowest worker sets the pace.
4. **Load imbalance**: unequal work. We print it as `imbalance %` (max/min compute time).
5. **Hardware effects**: turbo boost lowers the clock when many cores are busy;
   **hyper-threads** share one physical core's FPU, so going past the *physical* core count gives
   little gain; **oversubscription** (P×T > cores) causes context switching.
6. **Bad binding**: Open MPI's default pins a rank to one core, so all its threads share it
   (hence `--bind-to none`).
7. **Small N**: for N ≈ 10⁴–10⁶ the overhead exceeds the work, so the parallel run is
   **slower** than sequential. The problem-size plot shows this crossover, which is a good point for the report.

**Superlinear speedup** (S > p) is occasionally seen because of cache effects. It's unlikely here,
because Monte Carlo uses almost no memory (it's **compute-bound**, not memory-bound).

---

## 8. Measuring performance properly

- `MPI_Barrier` **before** starting the clock, so all ranks start together.
- Report the **maximum** time over ranks (`MPI_MAX`): a parallel job finishes when its slowest rank finishes.
- Time only the computation + reduction, not program start-up or printing.
- **Repeat** each run (REPEATS = 3) and use the mean; show the spread as error bars.
- Use the same compiler and flags (`-O3 -march=native`) for the sequential and parallel builds.
- Use the **sequential program** as T₁ (not the parallel one with p = 1), which is the honest baseline.
- Close other heavy programs, and keep the laptop plugged in (power-saving lowers the clock).

---

## 9. The Monte Carlo maths

- **Pi**: the quarter circle covers π/4 of the unit square, so P(hit) = π/4 and π ≈ 4·hits/N.
  Standard error = 4·√(p(1−p)/N) with p = hits/N.
- **Option**: under risk-neutral GBM, S_T = S₀·exp((r − σ²/2)T + σ√T·Z).
  Price = e^(−rT)·E[max(S_T − K, 0)].
  Standard error = e^(−rT)·√(Var(payoff)/N), computed from Σpayoff and Σpayoff².
  That's why we reduce **two** numbers.
- **Box-Muller** turns two uniforms into two independent N(0,1) values; we cache the second one.
- **Black-Scholes** call = S₀·Φ(d₁) − K·e^(−rT)·Φ(d₂), the exact answer we validate against.
- **Convergence rate**: the error falls as **1/√N** regardless of dimension. 4× the trials halves the
  error, which is why so many trials, and therefore parallelism, are needed.

---

## 10. Likely viva questions (with short answers)

1. **Why is the problem embarrassingly parallel?** Trials are independent; the only communication
   is one reduction at the end.
2. **Why hybrid and not pure MPI?** It matches clusters of multi-core nodes: fewer ranks, less
   memory, cheaper reductions. Threads share memory without copying.
3. **What does `reduction(+:hits)` do?** It gives each thread a private copy initialised to 0 and
   adds the copies at the join, avoiding a race without locks.
4. **What would happen with a shared counter and `hits++`?** A data race: lost updates and a wrong
   (too small) π. `critical`/`atomic` fix it but serialise the loop.
5. **What is false sharing?** Different threads write different variables on the same cache line,
   so the cores keep invalidating each other's caches. Reduction avoids it.
6. **Why not `rand()`?** Shared global state means it's not thread-safe and serialises; the same seed
   gives duplicate samples.
7. **How do you guarantee independent random streams?** xoshiro jump-ahead gives every
   (rank, thread) a disjoint 2¹²⁸-long sub-sequence.
8. **Why `schedule(static)`?** Every iteration costs the same, so equal chunks are perfectly balanced
   with no scheduling overhead.
9. **Why `MPI_THREAD_FUNNELED`?** Only the master thread calls MPI, outside parallel regions.
10. **MPI_Reduce vs MPI_Allreduce?** Result on the root only vs on every rank.
11. **Complexity of the reduction?** O(log P) with a tree, vs O(P) for a naive loop at the root.
12. **State Amdahl's law. What limits your speedup?** S ≤ 1/f. Our f is tiny; the practical limits
    are core count, hyper-threading, turbo-clock drops and start-up overhead.
13. **Strong vs weak scaling?** Fixed total N vs fixed N per worker.
14. **Why is the parallel version slower for small N?** The fixed overhead (thread fork, MPI
    synchronisation) exceeds the tiny amount of work.
15. **Why do 2×2 and 4×1 give slightly different π?** They use different random streams; both
    are valid samples and both are within the standard error.
16. **How did you verify correctness?** seq == hybrid 1×1 bit-for-bit; all configurations within
    4 standard errors; the error follows 1/√N; the option price matches Black-Scholes.
17. **What is the Karp-Flatt metric telling you?** The experimentally measured serial fraction.
    If it rises with p, the cause is parallel overhead rather than serial code.
18. **Why `--bind-to none`?** Otherwise Open MPI pins each rank to one core and its threads
    can't spread out.
