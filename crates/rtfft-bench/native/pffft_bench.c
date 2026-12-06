/* SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
 * SPDX-License-Identifier: MPL-2.0
 *
 * PFFFT (marton78/pffft, f32 + f64) roundtrip benchmark emitting the unified CSV schema.
 *
 * Two rows per (domain, kind, N):
 *   "PFFFT (Ordered+1/N)"  pffft_transform_ordered forward + backward, then 1/N scale;
 *                          spectrum in the canonical interleaved order.
 *   "PFFFT (Unordered raw)" pffft_transform forward + backward in PFFFT's internal z-domain
 *                          order (no reordering), then 1/N scale so that y ~= x still holds.
 * Suites: rfft_pow2 (64..16384), cfft_pow2 (64..65536), mixed_radix (480..3072; sizes PFFFT
 * rejects are reported on stderr and skipped). Build: -O3 -march=native (see run_native_bench.sh).
 */
#include "bench_common.h"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"

#define DEFINE_PFFFT(T, P, SETUP, DOMAIN)                                                           \
    typedef struct {                                                                                \
        SETUP *s;                                                                                   \
        int n, len, ordered;                                                                        \
        T *in, *buf, *work;                                                                         \
        double *x, *y;                                                                              \
    } st_##P;                                                                                       \
                                                                                                    \
    static double run_##P(void *p, int check) {                                                    \
        st_##P *st = (st_##P *)p;                                                                   \
        const T scale = (T)1 / (T)st->n;                                                            \
        if (st->ordered) {                                                                          \
            P##_transform_ordered(st->s, st->in, st->buf, st->work, PFFFT_FORWARD);                 \
            P##_transform_ordered(st->s, st->buf, st->buf, st->work, PFFFT_BACKWARD);               \
        } else {                                                                                    \
            P##_transform(st->s, st->in, st->buf, st->work, PFFFT_FORWARD);                         \
            P##_transform(st->s, st->buf, st->buf, st->work, PFFFT_BACKWARD);                       \
        }                                                                                           \
        for (int i = 0; i < st->len; i++) st->buf[i] *= scale;                                      \
        if (!check) return 0.0;                                                                     \
        double sig = 0.0, err = 0.0;                                                                \
        for (int i = 0; i < st->len; i++) st->y[i] = (double)st->buf[i];                            \
        bc_snr_acc(st->x, st->y, st->len, &sig, &err);                                              \
        return bc_snr_db(sig, err);                                                                 \
    }                                                                                               \
                                                                                                    \
    /* Returns 0 (and logs) when PFFFT rejects the size. */                                         \
    static int init_##P(st_##P *st, bc_case *c, const char *kind, int n, int cplx, int ordered) {   \
        pffft_transform_t t = cplx ? PFFFT_COMPLEX : PFFFT_REAL;                                    \
        st->s = P##_new_setup(n, t);                                                                \
        if (!st->s) {                                                                               \
            fprintf(stderr, "SKIP PFFFT %s %s N=%d: size rejected by " #P "_new_setup\n", DOMAIN,   \
                    kind, n);                                                                       \
            return 0;                                                                               \
        }                                                                                           \
        st->n = n;                                                                                  \
        st->len = cplx ? 2 * n : n;                                                                 \
        st->ordered = ordered;                                                                      \
        st->in = (T *)P##_aligned_malloc(sizeof(T) * (size_t)st->len);                              \
        st->buf = (T *)P##_aligned_malloc(sizeof(T) * (size_t)st->len);                             \
        st->work = (T *)P##_aligned_malloc(sizeof(T) * (size_t)st->len);                            \
        st->x = (double *)malloc(sizeof(double) * (size_t)st->len);                                 \
        st->y = (double *)malloc(sizeof(double) * (size_t)st->len);                                 \
        bc_signal(st->x, st->len, 0x5EEDULL ^ (unsigned long long)n);                               \
        for (int i = 0; i < st->len; i++) {                                                         \
            st->in[i] = (T)st->x[i];                                                                \
            st->x[i] = (double)st->in[i]; /* reference = quantized input */                         \
        }                                                                                           \
        memset(c, 0, sizeof(*c));                                                                   \
        c->engine = ordered ? "PFFFT (Ordered+1/N)" : "PFFFT (Unordered raw)";                     \
        c->lang = "c";                                                                              \
        c->domain = DOMAIN;                                                                         \
        c->kind = kind;                                                                             \
        c->layout = ordered ? "Ordered+1/N" : "Unordered+1/N";                                      \
        c->n = n;                                                                                   \
        c->flops = bc_flops(n, cplx);                                                               \
        c->run = run_##P;                                                                           \
        c->state = st;                                                                              \
        return 1;                                                                                   \
    }                                                                                               \
                                                                                                    \
    static void free_##P(st_##P *st) {                                                              \
        P##_destroy_setup(st->s);                                                                   \
        P##_aligned_free(st->in);                                                                   \
        P##_aligned_free(st->buf);                                                                  \
        P##_aligned_free(st->work);                                                                 \
        free(st->x);                                                                                \
        free(st->y);                                                                                \
    }

DEFINE_PFFFT(float, pffft, PFFFT_Setup, "f32")
DEFINE_PFFFT(double, pffftd, PFFFTD_Setup, "f64")

/* Builds, verifies and times the 4 PFFFT variants (f32/f64 x ordered/unordered) of one size. */
static void run_size(bc_ctx *ctx, const char *kind, int n, int cplx) {
    st_pffft sf[2];
    st_pffftd sd[2];
    int ok_f[2] = {0, 0}, ok_d[2] = {0, 0};
    bc_case cases[4];
    int k = 0;
    for (int o = 0; o < 2; o++) {
        int ordered = 1 - o;
        if ((ok_f[o] = init_pffft(&sf[o], &cases[k], kind, n, cplx, ordered)) && bc_verify(ctx, &cases[k])) k++;
        if ((ok_d[o] = init_pffftd(&sd[o], &cases[k], kind, n, cplx, ordered)) && bc_verify(ctx, &cases[k])) k++;
    }
    bc_run_group(ctx, cases, k);
    for (int o = 0; o < 2; o++) {
        if (ok_f[o]) free_pffft(&sf[o]);
        if (ok_d[o]) free_pffftd(&sd[o]);
    }
}

int main(int argc, char **argv) {
    static const int mixed[] = {480, 960, 1000, 1920, 3072};
    bc_ctx ctx;
    bc_parse(&ctx, argc, argv);
    fprintf(stderr, "PFFFT f32 SIMD: %s, f64 SIMD: %s\n", pffft_simd_arch(), pffftd_simd_arch());
    for (int n = 64; n <= 16384; n *= 2) run_size(&ctx, "rfft_pow2", n, 0);
    for (int n = 64; n <= 65536; n *= 2) run_size(&ctx, "cfft_pow2", n, 1);
    for (size_t i = 0; i < sizeof mixed / sizeof mixed[0]; i++) run_size(&ctx, "mixed_radix", mixed[i], 1);
    return ctx.failures ? 3 : 0;
}
