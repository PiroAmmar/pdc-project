#include <stdio.h>
#include <time.h>
#include "mc_common.h"
#include "mc_cli.h"

static double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    config_t cfg;
    int rc = parse_args(argc, argv, &cfg);
    if (rc) return rc < 0 ? 1 : 0;

    const unsigned long long N = cfg.trials;

    if (!cfg.csv)
        printf("N=%llu seed=%llu\n", N, (unsigned long long)cfg.seed);

    if (cfg.run_pi) {
        rng_t rng;
        rng_stream(&rng, cfg.seed, 0, 0);

        double t0 = wall_time();
        unsigned long long hits = 0;
        for (unsigned long long i = 0; i < N; i++)
            hits += (unsigned long long)pi_trial(&rng);
        double t = wall_time() - t0;

        double pi_est = 4.0 * (double)hits / (double)N;
        double p      = (double)hits / (double)N;
        double se     = 4.0 * sqrt(p * (1.0 - p) / (double)N);
        double err    = fabs(pi_est - M_PI);

        if (cfg.csv)
            printf("seq,pi,1,1,%llu,%.6f,%.12f,%.12f,%.3e,%.3e\n", N, t, pi_est, M_PI, err, se);
        else
            printf("pi:     %.10f  err=%.3e  se=%.3e  time=%.3fs\n", pi_est, err, se, t);
    }

    if (cfg.run_option) {
        rng_t rng;
        rng_stream(&rng, cfg.seed, 0, 0);
        const option_t *o = &cfg.opt;
        gbm_t g = gbm_prepare(o);

        double t0 = wall_time();
        double sum = 0.0, sumsq = 0.0;
        for (unsigned long long i = 0; i < N; i++) {
            double pay = option_trial(&rng, o, &g);
            sum   += pay;
            sumsq += pay * pay;
        }
        double t = wall_time() - t0;

        double price, se;
        option_finish(o, sum, sumsq, N, &price, &se);
        double bs  = black_scholes(o);
        double err = fabs(price - bs);

        if (cfg.csv)
            printf("seq,option,1,1,%llu,%.6f,%.12f,%.12f,%.3e,%.3e\n", N, t, price, bs, err, se);
        else
            printf("option: %.10f  bs=%.10f  err=%.3e  se=%.3e  time=%.3fs\n",
                   price, bs, err, se, t);
    }
    return 0;
}
