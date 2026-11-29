#ifndef MC_COMMON_H
#define MC_COMMON_H

#include <stdint.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* xoshiro256** */
typedef struct {
    uint64_t s[4];
    int      has_spare;
    double   spare;
} rng_t;

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(rng_t *r)
{
    uint64_t *s = r->s;
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

static inline uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_t *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
    r->has_spare = 0;
    r->spare = 0.0;
}

static inline void rng_apply_jump(rng_t *r, const uint64_t J[4])
{
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 64; b++) {
            if (J[i] & (UINT64_C(1) << b)) {
                s0 ^= r->s[0]; s1 ^= r->s[1]; s2 ^= r->s[2]; s3 ^= r->s[3];
            }
            rng_next(r);
        }
    r->s[0] = s0; r->s[1] = s1; r->s[2] = s2; r->s[3] = s3;
}

/* 2^128 steps */
static inline void rng_jump(rng_t *r)
{
    static const uint64_t J[4] = { 0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
                                   0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL };
    rng_apply_jump(r, J);
}

/* 2^192 steps */
static inline void rng_long_jump(rng_t *r)
{
    static const uint64_t LJ[4] = { 0x76e15d3efefdcbbfULL, 0xc5004e441c522fb3ULL,
                                    0x77710069854ee241ULL, 0x39109bb02acbe635ULL };
    rng_apply_jump(r, LJ);
}

/* one long_jump per rank, one jump per thread */
static inline void rng_stream(rng_t *r, uint64_t seed, int rank, int thread)
{
    rng_seed(r, seed);
    for (int i = 0; i < rank; i++)   rng_long_jump(r);
    for (int i = 0; i < thread; i++) rng_jump(r);
}

static inline double rng_uniform(rng_t *r)
{
    return (double)(rng_next(r) >> 11) * 0x1.0p-53;
}

/* Box-Muller */
static inline double rng_normal(rng_t *r)
{
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1 = rng_uniform(r);
    double u2 = rng_uniform(r);
    if (u1 < 1e-300) u1 = 1e-300;
    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(2.0 * M_PI * u2);
    r->has_spare = 1;
    return mag * cos(2.0 * M_PI * u2);
}

static inline int pi_trial(rng_t *r)
{
    double x = rng_uniform(r);
    double y = rng_uniform(r);
    return (x * x + y * y <= 1.0);
}

typedef struct {
    double S0;
    double K;
    double r;
    double sigma;
    double T;
    int    is_put;
} option_t;

typedef struct { double drift, vol_sqrt_t; } gbm_t;

static inline gbm_t gbm_prepare(const option_t *o)
{
    gbm_t g;
    g.drift      = (o->r - 0.5 * o->sigma * o->sigma) * o->T;
    g.vol_sqrt_t = o->sigma * sqrt(o->T);
    return g;
}

static inline double option_trial(rng_t *r, const option_t *o, const gbm_t *g)
{
    double z  = rng_normal(r);
    double ST = o->S0 * exp(g->drift + g->vol_sqrt_t * z);
    double p  = o->is_put ? (o->K - ST) : (ST - o->K);
    return p > 0.0 ? p : 0.0;
}

static inline double norm_cdf(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }

static inline double black_scholes(const option_t *o)
{
    double sqT = sqrt(o->T);
    double d1 = (log(o->S0 / o->K) + (o->r + 0.5 * o->sigma * o->sigma) * o->T) / (o->sigma * sqT);
    double d2 = d1 - o->sigma * sqT;
    double df = exp(-o->r * o->T);
    if (o->is_put) return o->K * df * norm_cdf(-d2) - o->S0 * norm_cdf(-d1);
    return o->S0 * norm_cdf(d1) - o->K * df * norm_cdf(d2);
}

static inline void option_finish(const option_t *o, double sum, double sumsq,
                                 unsigned long long n, double *price, double *stderr_out)
{
    double df   = exp(-o->r * o->T);
    double mean = sum / (double)n;
    double var  = sumsq / (double)n - mean * mean;
    if (var < 0) var = 0;
    *price      = df * mean;
    *stderr_out = df * sqrt(var / (double)n);
}

static inline void block_range(unsigned long long N, int P, int id,
                               unsigned long long *count, unsigned long long *start)
{
    unsigned long long base = N / (unsigned long long)P;
    unsigned long long rem  = N % (unsigned long long)P;
    unsigned long long uid  = (unsigned long long)id;
    *count = base + (uid < rem ? 1ULL : 0ULL);
    *start = uid * base + (uid < rem ? uid : rem);
}

#endif
