// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0
//
// KFR (GPLv2+) roundtrip benchmark emitting the unified CSV schema.
//
// License isolation: this harness is compiled standalone against a temporary KFR checkout
// ($TMPDIR/kfr, see scripts/run_native_bench.sh). No KFR source is vendored in this repository
// and nothing here is linked into the MPL-2.0 Rust crates; the only artifact kept is the CSV.
//
// Contract: forward + normalized 1/N inverse (y ~= x), SNR pre-verified (f32 > 100 dB,
// f64 > 260 dB). Suites: rfft_pow2 (dft_plan_real), cfft_pow2 / mixed_radix / bluestein_prime
// (dft_plan, arbitrary length), fft_2d (dft_plan_md<T, 2>). Spectra are interleaved complex.

#include "bench_common.h"

#include <kfr/base.hpp>
#include <kfr/dft.hpp>

#include <memory>
#include <vector>

using kfr::complex;
using kfr::u8;

namespace {

template <typename T> constexpr const char* domain_of() { return sizeof(T) == 4 ? "f32" : "f64"; }

// Common state: reference input (quantized), scratch, output, SNR check.
template <typename T> struct Base {
    int n = 0, len = 0;  // len = scalar count of the time-domain buffer
    std::vector<double> x, y;
    std::vector<u8> temp;
    virtual ~Base() = default;
    virtual void roundtrip() = 0;
    virtual const T* out() const = 0;

    double check() {
        for (int i = 0; i < len; i++) y[i] = double(out()[i]);
        double sig = 0.0, err = 0.0;
        bc_snr_acc(x.data(), y.data(), len, &sig, &err);
        return bc_snr_db(sig, err);
    }
    void init_x(unsigned long long seed) {
        x.resize(size_t(len));
        y.resize(size_t(len));
        bc_signal(x.data(), len, seed);
        for (auto& v : x) v = double(T(v));  // reference = quantized input
    }
};

template <typename T> struct Real final : Base<T> {
    kfr::dft_plan_real<T> plan;
    std::vector<T> in, outv;
    std::vector<complex<T>> spec;
    explicit Real(int n) : plan(size_t(n)) {
        this->n = this->len = n;
        this->init_x(0x5EEDULL ^ unsigned(n));
        in.assign(this->x.begin(), this->x.end());
        outv.resize(size_t(n));
        spec.resize(plan.complex_size());
        this->temp.resize(plan.temp_size);
    }
    void roundtrip() override {
        const T s = T(1) / T(this->n);
        plan.execute(spec.data(), in.data(), this->temp.data(), kfr::cdirect_t{});
        plan.execute(outv.data(), spec.data(), this->temp.data(), kfr::cinvert_t{});
        for (auto& v : outv) v *= s;
    }
    const T* out() const override { return outv.data(); }
};

// 1D (any length) and 2D complex share the same buffers; Plan provides execute(out, in, temp, inv).
template <typename T, typename Plan> struct Cplx final : Base<T> {
    Plan plan;
    std::vector<complex<T>> in, spec, outv;
    template <typename Shape> Cplx(Shape shape, int n) : plan(shape) {
        this->n = n;
        this->len = 2 * n;
        this->init_x(0xC0FEULL ^ unsigned(n));
        in.resize(size_t(n));
        for (int i = 0; i < n; i++) in[size_t(i)] = complex<T>(T(this->x[2 * i]), T(this->x[2 * i + 1]));
        spec.resize(size_t(n));
        outv.resize(size_t(n));
        this->temp.resize(plan.temp_size);
    }
    void roundtrip() override {
        const T s = T(1) / T(this->n);
        plan.execute(spec.data(), in.data(), this->temp.data(), false);
        plan.execute(outv.data(), spec.data(), this->temp.data(), true);
        T* p = reinterpret_cast<T*>(outv.data());
        for (int i = 0; i < this->len; i++) p[i] *= s;
    }
    const T* out() const override { return reinterpret_cast<const T*>(outv.data()); }
};

template <typename T> double run_fn(void* st, int check) {
    auto* b = static_cast<Base<T>*>(st);
    b->roundtrip();
    return check ? b->check() : 0.0;
}

struct Group {
    std::vector<std::unique_ptr<Base<float>>> f;
    std::vector<std::unique_ptr<Base<double>>> d;
    bc_case cases[BC_MAX_CASES];
    int k = 0;

    template <typename T>
    void add(bc_ctx* ctx, std::unique_ptr<Base<T>> st, const char* kind, const char* layout, int n,
             int cplx) {
        bc_case& c = cases[k];
        std::memset(&c, 0, sizeof c);
        c.engine = "KFR";
        c.lang = "cpp";
        c.domain = domain_of<T>();
        c.kind = kind;
        c.layout = layout;
        c.n = n;
        c.flops = bc_flops(n, cplx);
        c.run = run_fn<T>;
        c.state = st.get();
        if (bc_verify(ctx, &c)) k++;
        if constexpr (sizeof(T) == 4) f.push_back(std::move(st));
        else d.push_back(std::move(st));
    }
};

template <typename T> std::unique_ptr<Base<T>> cplx_1d(int n) {
    return std::make_unique<Cplx<T, kfr::dft_plan<T>>>(size_t(n), n);
}

template <typename T> std::unique_ptr<Base<T>> cplx_2d(int side) {
    return std::make_unique<Cplx<T, kfr::dft_plan_md<T, 2>>>(kfr::shape<2>{size_t(side), size_t(side)},
                                                            side * side);
}

void run_1d(bc_ctx* ctx, const char* kind, int n) {
    Group g;
    g.add<float>(ctx, cplx_1d<float>(n), kind, "AoS+1/N", n, 1);
    g.add<double>(ctx, cplx_1d<double>(n), kind, "AoS+1/N", n, 1);
    bc_run_group(ctx, g.cases, g.k);
}

}  // namespace

int main(int argc, char** argv) {
    bc_ctx ctx;
    bc_parse(&ctx, argc, argv);
    fprintf(stderr, "%s\n", kfr::library_version_dft());
    for (int n = 64; n <= 16384; n *= 2) {
        Group g;
        g.add<float>(&ctx, std::make_unique<Real<float>>(n), "rfft_pow2", "CCs+1/N", n, 0);
        g.add<double>(&ctx, std::make_unique<Real<double>>(n), "rfft_pow2", "CCs+1/N", n, 0);
        bc_run_group(&ctx, g.cases, g.k);
    }
    for (int n = 64; n <= 65536; n *= 2) run_1d(&ctx, "cfft_pow2", n);
    for (int n : {480, 960, 1000, 1920, 3072}) run_1d(&ctx, "mixed_radix", n);
    for (int n : {127, 499, 1009, 2003}) run_1d(&ctx, "bluestein_prime", n);
    for (int side : {32, 64, 128, 256}) {
        Group g;
        g.add<float>(&ctx, cplx_2d<float>(side), "fft_2d", "Normal", side * side, 1);
        g.add<double>(&ctx, cplx_2d<double>(side), "fft_2d", "Normal", side * side, 1);
        bc_run_group(&ctx, g.cases, g.k);
    }
    return ctx.failures ? 3 : 0;
}
