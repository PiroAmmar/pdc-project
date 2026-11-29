#ifndef MC_CLI_H
#define MC_CLI_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mc_common.h"

typedef struct {
    int run_pi, run_option;
    unsigned long long trials;
    uint64_t seed;
    int threads;
    int csv;
    option_t opt;
} config_t;

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [-m pi|option|both] [-n trials] [-s seed] [-t threads] [-c]\n"
        "          [--S0 v] [--K v] [--r v] [--sigma v] [--T v] [--put]\n", prog);
}

static int parse_args(int argc, char **argv, config_t *c)
{
    c->run_pi = 1; c->run_option = 1;
    c->trials = 100000000ULL;
    c->seed = 12345;
    c->threads = 0;
    c->csv = 0;
    c->opt = (option_t){ .S0 = 100, .K = 100, .r = 0.05, .sigma = 0.2, .T = 1.0, .is_put = 0 };

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define NEED_VAL() do { if (!v) { usage(argv[0]); return -1; } i++; } while (0)
        if (!strcmp(a, "-m")) {
            NEED_VAL();
            if      (!strcmp(v, "pi"))     { c->run_pi = 1; c->run_option = 0; }
            else if (!strcmp(v, "option")) { c->run_pi = 0; c->run_option = 1; }
            else if (!strcmp(v, "both"))   { c->run_pi = 1; c->run_option = 1; }
            else { usage(argv[0]); return -1; }
        }
        else if (!strcmp(a, "-n"))      { NEED_VAL(); c->trials = (unsigned long long)strtod(v, NULL); }
        else if (!strcmp(a, "-s"))      { NEED_VAL(); c->seed = strtoull(v, NULL, 10); }
        else if (!strcmp(a, "-t"))      { NEED_VAL(); c->threads = atoi(v); }
        else if (!strcmp(a, "-c"))      { c->csv = 1; }
        else if (!strcmp(a, "--S0"))    { NEED_VAL(); c->opt.S0 = atof(v); }
        else if (!strcmp(a, "--K"))     { NEED_VAL(); c->opt.K = atof(v); }
        else if (!strcmp(a, "--r"))     { NEED_VAL(); c->opt.r = atof(v); }
        else if (!strcmp(a, "--sigma")) { NEED_VAL(); c->opt.sigma = atof(v); }
        else if (!strcmp(a, "--T"))     { NEED_VAL(); c->opt.T = atof(v); }
        else if (!strcmp(a, "--put"))   { c->opt.is_put = 1; }
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(argv[0]); return 1; }
        else { fprintf(stderr, "unknown option: %s\n", a); usage(argv[0]); return -1; }
#undef NEED_VAL
    }
    if (c->trials == 0) { fprintf(stderr, "trials must be > 0\n"); return -1; }
    return 0;
}

#define CSV_HEADER "program,mode,procs,threads,trials,time_s,estimate,reference,abs_error,std_error"

#endif
