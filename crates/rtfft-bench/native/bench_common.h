/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
 * SPDX-License-Identifier: MPL-2.0
 *
 * Shared C/C++ harness core for the native competitor benchmarks (PFFFT, KFR).
 * Emits the exact CSV schema of `bench_export`:
 * engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db
 * Every case times `forward + normalized 1/N inverse` (y ~= x) after SNR pre-verification,
 * with ROUNDS interleaved (rotated-order) rounds of one >= 2 ms batch each.
 */
#ifndef RTFFT_BENCH_COMMON_H
#define RTFFT_BENCH_COMMON_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L // glibc hides clock_gettime under -std=c11
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX // windows.h min/max macros break KFR and <algorithm>
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN // skips rpcndr.h (`#define small char` breaks KFR)
#endif
#include <windows.h>
#undef small
static double bc_now_ns(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)f.QuadPart;
}
#else
#include <time.h>
static double bc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define BC_ARCH "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define BC_ARCH "aarch64"
#else
#define BC_ARCH "unknown"
#endif

#define BC_AMP 0.9
#define BC_BATCH_NS 2.0e6
#define BC_MAX_CASES 16
#define BC_MAX_ROUNDS 101

typedef struct {
    int rounds;
    const char *cpu;
    const char *evidence;
    int failures;
} bc_ctx;

/* One roundtrip; when `check` != 0 returns the roundtrip SNR in dB. */
typedef double (*bc_run_fn)(void *state, int check);

typedef struct {
    const char *engine, *lang, *domain, *kind, *layout;
    int n;
    double flops, snr_db;
    bc_run_fn run;
    void *state;
    long calls;
    double samples[BC_MAX_ROUNDS];
} bc_case;

/* Deterministic uniform [-AMP, AMP) generator (xorshift64, same as the Rust harness). */
static void bc_signal(double *out, int len, unsigned long long seed) {
    unsigned long long s = seed | 1ULL;
    for (int i = 0; i < len; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        double u = (double)(s >> 11) / 9007199254740992.0;
        out[i] = BC_AMP * (2.0 * u - 1.0);
    }
}

/* Accumulates sum |x|^2 and sum |y - x|^2 for an SNR. */
static void bc_snr_acc(const double *x, const double *y, int len, double *sig, double *err) {
    for (int i = 0; i < len; i++) {
        double d = y[i] - x[i];
        *sig += x[i] * x[i];
        *err += d * d;
    }
}

static double bc_snr_db(double sig, double err) {
    return err == 0.0 ? INFINITY : 10.0 * log10(sig / err);
}

static double bc_flops(int n, int complex_kind) {
    double base = (double)n * log2((double)n);
    return complex_kind ? 10.0 * base : 5.0 * base;
}

static double bc_min_snr(const char *domain) {
    return strcmp(domain, "f64") == 0 ? 260.0 : 100.0;
}

static int bc_cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Verifies a case; on contract failure logs to stderr, bumps `failures` and returns 0. */
static int bc_verify(bc_ctx *ctx, bc_case *c) {
    c->snr_db = c->run(c->state, 1);
    if (!(c->snr_db > bc_min_snr(c->domain))) {
        fprintf(stderr, "CONTRACT FAILURE %s %s %s N=%d: SNR %.2f dB\n", c->engine, c->domain, c->kind,
                c->n, c->snr_db);
        ctx->failures++;
        return 0;
    }
    return 1;
}

/* Times `k` verified cases with interleaved rounds and prints one CSV row per case. */
static void bc_run_group(const bc_ctx *ctx, bc_case *cases, int k) {
    for (int i = 0; i < k; i++) {
        for (int w = 0; w < 3; w++) cases[i].run(cases[i].state, 0);
        double t0 = bc_now_ns();
        cases[i].run(cases[i].state, 0);
        double one = bc_now_ns() - t0;
        long calls = (long)(BC_BATCH_NS / (one > 1.0 ? one : 1.0));
        cases[i].calls = calls < 2 ? 2 : (calls > 200000 ? 200000 : calls);
    }
    for (int r = 0; r < ctx->rounds; r++) {
        for (int off = 0; off < k; off++) {
            bc_case *c = &cases[(r + off) % k];
            double t0 = bc_now_ns();
            for (long j = 0; j < c->calls; j++) c->run(c->state, 0);
            c->samples[r] = (bc_now_ns() - t0) / (double)c->calls;
        }
    }
    for (int i = 0; i < k; i++) {
        bc_case *c = &cases[i];
        qsort(c->samples, (size_t)ctx->rounds, sizeof(double), bc_cmp);
        double mn = c->samples[0], med = c->samples[ctx->rounds / 2];
        double p95 = c->samples[((ctx->rounds - 1) * 95 + 99) / 100];
        printf("%s,%s,%s,%s,%s,%s,%s,%s,%d,%.3f,%.3f,%.3f,%.4f,%.3f\n", c->engine, c->lang, c->domain,
               c->kind, c->layout, BC_ARCH, ctx->cpu, ctx->evidence, c->n, mn, med, p95, c->flops / mn,
               c->snr_db);
        fprintf(stderr, "  %-26s %s %-15s N=%-6d min %12.1f ns  SNR %.1f dB\n", c->engine, c->domain,
                c->kind, c->n, mn, c->snr_db);
    }
    fflush(stdout);
}

/* Parses `--rounds R --cpu LABEL --evidence STATUS --header 0|1`; returns print-header flag. */
static int bc_parse(bc_ctx *ctx, int argc, char **argv) {
    int header = 1;
    ctx->rounds = 21;
    ctx->cpu = "unspecified";
    ctx->evidence = "HOST_TESTED";
    ctx->failures = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--rounds")) ctx->rounds = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--cpu")) ctx->cpu = argv[i + 1];
        else if (!strcmp(argv[i], "--evidence")) ctx->evidence = argv[i + 1];
        else if (!strcmp(argv[i], "--header")) header = atoi(argv[i + 1]);
    }
    if (ctx->rounds < 1) ctx->rounds = 1;
    if (ctx->rounds > BC_MAX_ROUNDS) ctx->rounds = BC_MAX_ROUNDS;
    if (strchr(ctx->cpu, ',') || strchr(ctx->evidence, ',')) {
        fprintf(stderr, "labels must not contain commas\n");
        exit(2);
    }
    if (header)
        printf("engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db\n");
    return header;
}

#endif
