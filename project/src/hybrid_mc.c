#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>
#include "mc_common.h"
#include "mc_cli.h"

typedef struct {
    double compute_time;
    double reduce_time;
    double total_time;
} timing_t;

static unsigned long long pi_local(unsigned long long n_local, uint64_t seed, int rank)
{
    unsigned long long hits = 0;
    long long n = (long long)n_local;

    #pragma omp parallel reduction(+:hits)
    {
        rng_t rng;
        rng_stream(&rng, seed, rank, omp_get_thread_num());

        #pragma omp for schedule(static)
        for (long long i = 0; i < n; i++)
            hits += (unsigned long long)pi_trial(&rng);
    }
    return hits;
}

static void option_local(unsigned long long n_local, uint64_t seed, int rank,
                         const option_t *o, double *sum_out, double *sumsq_out)
{
    double sum = 0.0, sumsq = 0.0;
    long long n = (long long)n_local;
    gbm_t g = gbm_prepare(o);

    #pragma omp parallel reduction(+:sum, sumsq)
    {
        rng_t rng;
        rng_stream(&rng, seed, rank, omp_get_thread_num());

        #pragma omp for schedule(static)
        for (long long i = 0; i < n; i++) {
            double pay = option_trial(&rng, o, &g);
            sum   += pay;
            sumsq += pay * pay;
        }
    }
    *sum_out = sum;
    *sumsq_out = sumsq;
}

static void print_layout(int rank, int size, unsigned long long N)
{
    char name[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(name, &len);
    int nthreads = omp_get_max_threads();

    char *all_names = NULL;
    int  *all_threads = NULL;
    if (rank == 0) {
        all_names   = malloc((size_t)size * MPI_MAX_PROCESSOR_NAME);
        all_threads = malloc((size_t)size * sizeof(int));
    }
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               all_names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(&nthreads, 1, MPI_INT, all_threads, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        for (int r = 0; r < size; r++) {
            unsigned long long cnt, start;
            block_range(N, size, r, &cnt, &start);
            printf("rank %d (%s): threads=%d trials=%llu\n",
                   r, all_names + (size_t)r * MPI_MAX_PROCESSOR_NAME, all_threads[r], cnt);
        }
        printf("\n");
        free(all_names);
        free(all_threads);
    }
}

static void report_timing(const timing_t *t, int rank)
{
    double cmax, cmin, rmax;
    MPI_Reduce(&t->compute_time, &cmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->compute_time, &cmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t->reduce_time,  &rmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("  compute %.4f-%.4f s, reduce %.6f s\n", cmin, cmax, rmax);
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    config_t cfg;
    int rc = parse_args(argc, argv, &cfg);
    if (rc) {
        MPI_Finalize();
        return rc < 0 ? 1 : 0;
    }
    if (provided < MPI_THREAD_FUNNELED && rank == 0)
        fprintf(stderr, "warning: MPI_THREAD_FUNNELED not supported\n");

    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    int nthreads = omp_get_max_threads();

    const unsigned long long N = cfg.trials;

    unsigned long long n_local, start;
    block_range(N, size, rank, &n_local, &start);

    if (!cfg.csv) {
        if (rank == 0)
            printf("N=%llu procs=%d threads=%d seed=%llu\n",
                   N, size, nthreads, (unsigned long long)cfg.seed);
        print_layout(rank, size, N);
    }

    if (cfg.run_pi) {
        timing_t tm;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        unsigned long long local_hits = pi_local(n_local, cfg.seed, rank);
        double t1 = MPI_Wtime();

        unsigned long long global_hits = 0;
        MPI_Reduce(&local_hits, &global_hits, 1, MPI_UNSIGNED_LONG_LONG,
                   MPI_SUM, 0, MPI_COMM_WORLD);
        double t2 = MPI_Wtime();

        tm.compute_time = t1 - t0;
        tm.reduce_time  = t2 - t1;
        tm.total_time   = t2 - t0;

        double tmax;
        MPI_Reduce(&tm.total_time, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double pi_est = 4.0 * (double)global_hits / (double)N;
            double p      = (double)global_hits / (double)N;
            double se     = 4.0 * sqrt(p * (1.0 - p) / (double)N);
            double err    = fabs(pi_est - M_PI);
            if (cfg.csv)
                printf("hybrid,pi,%d,%d,%llu,%.6f,%.12f,%.12f,%.3e,%.3e\n",
                       size, nthreads, N, tmax, pi_est, M_PI, err, se);
            else
                printf("pi:     %.10f  err=%.3e  se=%.3e  time=%.3fs\n",
                       pi_est, err, se, tmax);
        }
        if (!cfg.csv) report_timing(&tm, rank);
    }

    if (cfg.run_option) {
        timing_t tm;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        double local[2], global[2] = {0.0, 0.0};
        option_local(n_local, cfg.seed, rank, &cfg.opt, &local[0], &local[1]);
        double t1 = MPI_Wtime();

        MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        double t2 = MPI_Wtime();

        tm.compute_time = t1 - t0;
        tm.reduce_time  = t2 - t1;
        tm.total_time   = t2 - t0;

        double tmax;
        MPI_Reduce(&tm.total_time, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double price, se;
            option_finish(&cfg.opt, global[0], global[1], N, &price, &se);
            double bs  = black_scholes(&cfg.opt);
            double err = fabs(price - bs);
            if (cfg.csv)
                printf("hybrid,option,%d,%d,%llu,%.6f,%.12f,%.12f,%.3e,%.3e\n",
                       size, nthreads, N, tmax, price, bs, err, se);
            else
                printf("option: %.10f  bs=%.10f  err=%.3e  se=%.3e  time=%.3fs\n",
                       price, bs, err, se, tmax);
        }
        if (!cfg.csv) report_timing(&tm, rank);
    }

    MPI_Finalize();
    return 0;
}
