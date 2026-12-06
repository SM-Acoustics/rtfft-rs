<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# RFFT SIMD em Rust seguro: revisão de literatura e síntese arquitetural

**Projeto:** `SM-Acoustics/rtfft-rs` (pré-release `0.1.0`) | **Data:** 5 de dezembro de 2026

> **Nota de Verificação e Errata (auditoria contra o código real de `rtfft-rs` e `fearless_simd 1.3.0`):**
> 1. **`fearless_simd 1.3.0` confirmado no crates.io e `Cargo.lock`:** a versão `1.3.0` está resolvida e compilando em Rust 1.89+ / 1.100.1. Além de `mul_add`/`mul_sub`, a API segura expõe nativamente `reverse()` (`swizzle_dyn`) e `slide::<SHIFT>(b)` (`vextq_u8`/`ext` no NEON e `_mm_alignr_epi8`/`vpalignr` no AVX2). Em `neon.rs`, `mul_sub_f32x4(a, b, c)` expande para `mul_add_f32x4(a, b, -c)`, explicando o `fneg` observado; `(-ai).mul_add(s, ar * c)` baixa para `fmls` nativo sem `fneg`.
> 2. **Decomposição exata dos `163.616 B` (`159,78125 KiB`) de ROM em `exp/aosoa4-scratch`:** `TW_W1_COS` + `TW_W1_SIN` (`2 × 8188 × 4 = 65.504 B`, `s = 4..=4096`) + `TW_R4_PKT` (`1022 × 24 × 4 = 98.112 B`, `s = 8..=2048`), soma exata `163.616 B` (zero padding). Sob `--features compact-fft-rom`, a ROM permanece `16.388 B` (`4097 × 4 B`).
> 3. **Esclarecimento da tabela A78 (`exp/aosoa4-scratch` v2 vs `NativeFft` / `pffft`):** `AoSoA-4 v2` venceu `NativeFft` (`pffft` + SoA + `1/N`) em `N = 64` (`189,9` vs `229 ns`, `-17,1%`), `N = 256` (`728,4` vs `784 ns`, `-7,1%`), `N = 4096` (`14654` vs `14951 ns`, `-2,0%`) e `N = 16384` (`73076,5` vs `79897 ns`, `-8,5%`). O único tamanho com atraso de `+5,9%` frente ao `NativeFft` foi **`N = 1024`** (`3240,2` vs `3061 ns`); os `+14%..+20%` em `N = 256..4096` são contra `pffft Ordered` bruto (packed, sem normalização `1/N`).
> 4. **Staged FFT vs Monolítica:** em `rtfft-rs`, a monolítica usa Stockham out-of-place (`scratch == N`) e a staged usa DIT in-place em `(spec_re, spec_im)` (`scratch == []`). Elas têm ordens de arredondamento distintas e validam equivalência metrológica (`SNR > 120 dB`, não bitwise).
> 5. **Paridade inicial já implementada:** `rfft_forward` já usa seleção de paridade (`if (num_passes & 1) == 0 { swap }`), garantindo que o último passe Stockham termine sempre em `scratch` (evitando a cópia `B -> A` de `8N` bytes).
> 6. **Correção bibliográfica:** Ref. [4] (Dinechin et al., IEEE HPEC 2023) tem DOI `10.1109/HPEC58863.2023.10363536`; Ref. [26] (AutoFFT, Z. Li et al.) foi publicada em *IEEE TPDS* 2020, DOI `10.1109/TPDS.2020.2977629`.

---

## Resumo executivo

Este trabalho examina RFFT/IRFFT `binary32` de 64 a 16384 pontos sob restrições de segurança, memória e latência do projeto `SM-Acoustics/rtfft-rs`. A recomendação é uma família híbrida de planos estáticos: manter Stockham misto `AoSoA<const W>` (`W = 4` para NEON/SSE/WASM128, `W = 8` para AVX2+FMA, `W = 16` para AVX-512) com `TW_R4_PKT` como referência portátil, testar FFT real nativa vertical (`radf4`/`radb4`) nos tamanhos intermediários (especialmente `N = 1024`), auditar bloqueio/aliasing em `N >= 8192` no x86-64 Zen 1 e privilegiar DIT/DIF escalar com ROM compacta (`16.388 B`) em microcontroladores FPU (ESP32-P4 RV32F, Cortex-M4F/M7).

**Estado da evidência:** `[D]` dedução matemática/modelo explícito; `[L]` evidência de literatura ou manual; `[P]` dado medido no projeto; `[H]` hipótese analítica a validar em silício.

### Matriz inicial de decisão (`[H]` — prioridades de experimento)

`W` = lanes `f32`; `KB` = blocos vetoriais simultaneamente vivos. `R4/R8` = radix misto; `V` = real vertical; `B` = cache-blocked; `I` = in-place; `P` = twiddles empacotados (`TW_R4_PKT`); `Q` = quarter-wave (`16.388 B`); `S` = broadcast escalar.

| ISA / W | N 64–256 | N 512–4096 | N 8192–16384 | KB inicial / ROM |
|---|---|---|---|---|
| NEON / 4 | R4/R8 AoSoA-4 | AoSoA-4 P vs V (`N=1024`) | AoSoA-4 P / B | 1; testar 2 / P ou S |
| SSE4.2 / 4 | R4 AoSoA-4 | AoSoA-4 P vs V | AoSoA-4 P / B | 1 / P ou S |
| AVX2+FMA / 8 | R4 AoSoA-8 (testar W4 em `s=4`) | AoSoA-8 P vs V | AoSoA-8 P / B | 1 (evitar KB=4) / P (memory-fold) ou S |
| AVX-512 / 16 | W4/8/16 | R4/R8 AoSoA-16 vs V | B AoSoA-16 | 1; testar 2 / P ou S |
| WASM128 / 4 | R4 AoSoA-4 | R4 vs V | B / I | 1 / P ou Q |
| RV32F (ESP32-P4) / 1 | I R2/R4 | I R4 misto | I bloqueado | 1; testar 2 / Q |
| Cortex-M4F/M7 / 1 | I R2/R4 | I R4 misto | I bloqueado | 1; testar 2 / Q |

---

## 1. Corpus recente prioritário (2022–2026)

| Ref. | Evidência recuperada | Transferibilidade para `rtfft-rs` |
|---|---|---|
| [1] GFFT (ICPP 2023) | Grafo de tarefas e decomposição recursiva evitando loads estridados (1,17x FFTW Xeon, 1,18x AOCL-FFTW EPYC single-thread) | Alta para planejamento; não extrapolar speedup numérico |
| [2] OpenFFT (ICS 2023) | Busca 1D sensível a cache e tiling em ARM (3D multicore) | Moderada (3D/multicore != RFFT 1D) |
| [3] Simek & Šimeček (2023) | Vetorização 256/512b e bit-reversal cache-aware | Alta para alternativas x86 / staged DIT |
| [4] Dinechin et al. (HPEC 2023) | Lane-slicing in-place com partição de amostras e recorrências de twiddle | Moderada (recorrência precisa de reancoragem para >120 dB) |
| [5] He et al. (Euro-Par 2024) | FFTc/MLIR: layout explícito e geração de codelets | Alta para desenho de codelets portáveis |
| [6] SARComp (HPEC 2025) | Integração FFT com pipeline DSP vetorial | Moderada (domínio SAR) |
| [7] Sansone & Cococcioni (2023) | Armazenamento e AVX-512 em FFT recursiva | Moderada |
| [8] MoFFT (IEEE TPDS 2026) | Geração automática para ARM SME | Indireta (A78 não possui SME) |
| [9] Bergach (arXiv 2026, preprint) | Shortest-Path FFT: sequência de radices sensível ao estado de cache no Apple M1 | Hipótese promissora (H7) |
| [10] Seibel et al. (arXiv 2026, preprint) | FFT em RVV 1.0 (`juFFTe`) | Não transfere ao RV32F escalar do ESP32-P4 |

---

## 2. Eixos 1–3 — Formalismo, Layout `AoSoA<const W>`, Cache e Registradores

- **Fatoração de Kronecker (`[D]`):** para $N = m n$, entrada $a + m b$, saída $d + n c$: $F_{mn} = (F_m \otimes I_n) D_{m,n} (I_m \otimes F_n) L$, com $L: x[a+mb] \mapsto y[an+b]$ e $D_{m,n}[an+d] = e^{-2\pi i a d / (mn)}$.
- **Roofline hierárquico (`[D]`):** $OI_h = F/B_h$; para $N = 16384$ ($M = 8192$, $R4^5 R8$, $p = 6$ passes), $F \approx 532.480$ FLOPs e $8 N p = 786.432\text{ B}$ lógicos ($OI \approx 0,677\text{ FLOP/B}$ antes de twiddles e I/O). Borboleta R4 não trivial = 34 FLOPs (28 instruções vetoriais FMA: 16 add/sub + 6 mul + 6 FMA).
- **Layout `AoSoA<const W>` (`[D]`):** $q = \lfloor j/W \rfloor$, $l = j \bmod W$, $\text{re} = 2Wq + l$, $\text{im} = 2Wq + W + l$ (`32 / 64 / 128 B` para $W = 4 / 8 / 16$), bijeção exata em $N$ floats (zero padding).
- **Associatividade L1d (`[L]`):**
  - Cortex-A76/A78: 64 KiB, 4-way, 64 B -> 256 sets, período **16 KiB**.
  - AMD Zen 1 (`znver1`): 32 KiB, 8-way, 64 B -> 64 sets, período **4 KiB**.
  - AMD Zen 4: 32 KiB, 8-way, 64 B -> 64 sets [23].
  - Intel Golden Cove: 48 KiB, 12-way, 64 B -> 64 sets [21].
- **Orçamento de registradores (`[D]`):** R2 `8`, R4 `12` (sob demanda) / `16` (preload), R8 `20` (sob demanda) / `32` (preload). Em AVX2 (16 YMM), **`KB = 4` ou `KB = 2` com 6 TW excede os 16 registradores e causa spills** — usar `KB = 1` com `TW_R4_PKT` (permitindo *memory operand folding* `vfmadd231ps ymm, ymm, [mem]`).

---

## 3. Eixos 4–7 — Twiddles, Real Nativa Vertical, Safe Rust e MCU Escalar

| Perfil ROM (`rtfft-rs`) | Footprint exato | Características |
|---|---:|---|
| `compact-fft-rom` (`Q`) | **16.388 B** (`16,004 KiB`) | 4097 `f32` quarter-wave; obrigatório para MCUs restritos em Flash |
| Default PR #1 (`W1`) | **65.504 B** (`63,969 KiB`) | `TW_W1_COS` + `TW_W1_SIN` (`s = 4..=4096`); sintetiza `W^3` em runtime |
| `exp/aosoa4-scratch` v2 (`P`) | **163.616 B** (`159,781 KiB`) | `W1` (`65.504 B`) + `TW_R4_PKT` (`98.112 B`, `s = 8..=2048`); 1 ponteiro, `3x ldp q`, zero síntese de `W^3` |

- **Recorrência trigonométrica:** erro acumulado $|\delta_j| \lesssim j c u$ (`~2,44e-4` em `j = 1024`) viola o gate `SNR > 120 dB` (`< 1e-6`) — rejeitada sem reancoragem.
- **Real nativa vertical (`radf4`/`radb4`):** explica o último gap de `+5,9%` em `N = 1024` vs `NativeFft` (e `+14%..+20%` vs `pffft Ordered` bruto em `N = 256..4096`) no A78. Deve ser prototipada isoladamente (H2) sob o **mesmo contrato** (split SoA + `1/N` + `scratch == N`).
- **Rust 1.89 (`#![forbid(unsafe_code)]`):** usar `as_chunks::<W>()`, `as_rchunks::<W>()`, `[[f32; W]; 2]` (evitando `[f32; 2*W]` instável), `core::mem::swap` e auditar `slide::<SHIFT>` / `reverse()` de `fearless_simd 1.3.0`.
- **ESP32-P4 (`riscv32imafc`) e Cortex-M4F/M7:** PIE (`xespv`) é inteiro; manter `--features compact-fft-rom` (`16.388 B`) e testar `f32::mul_add` escalar verificando `fmadd.s`/`fmsub.s` e zero soft-float.

---

## 4. Roadmap Falsificável para `rtfft-rs`

| ID | Hipótese | Experimento isolado | Critério de aceitação |
|---|---|---|---|
| **H1** | `AoSoA-8` + `TW_R4_PKT_8` (e `KB = 1` em x86-64) elimina o *cliff* em `N = 8192/16384` no Zen 1 e evita spills em 16 YMM | Implementar `AoSoA-8` (`S::f32s::LEN == 8`) e medir em `AMD Ryzen 3 PRO 2300U (Zen 1, Windows 11)` (AVX2+FMA e SSE4.2) + auditoria de `[rsp` e `vperm2f128` | Queda significativa em `N >= 8192`, `0` spills em `[rsp`, `SNR > 120 dB`<br>**Medido (2026-12-05, PR #7):** no nível AVX2, AoSoA-8 vence AoSoA-4 + FMA por `8..26%` (`N >= 256`) em núcleos de 256 bits completos (EPYC 7763/9V74/9V45, Xeon 6975P/8573C), mas perde `9..28%` no Zen 1. Ambos são `Level::Avx2` e não há discriminador estático seguro sem CPUID (`core::arch`), então o AVX2 mantém AoSoA-4 + FMA (`docs/BENCHMARKS.md`). |
| **H2** | FFT real nativa 4-way vertical (`radf4`/`radb4`) fecha o último gap de `+5,9%` em `N = 1024` no A78 | Protótipo seguro `radf4`/`radb4` sob mesmo contrato (SoA + `1/N`, `scratch == N`) vs `AoSoA-4 v2` e `NativeFft` | `>= 5%` ganho em `N = 512..2048` com IC95%, zero regressão `> 3%` nos demais `N` |
| **H3** | `fearless_simd 1.3.0` `slide::<1>` / `slide::<3>` / `reverse()` iguala ou melhora `r2c_untangle` e `c2r_preprocess` | Troca isolada + `llvm-objdump` + `taskset 80` no A78 | `<=` instruções e `<=` latência em `N = 64..16384` |
| **H4** | Perfil de ROM modular preservando `compact-fft-rom` em `16.388 B` e atualizando contrato `rom_table_bytes()` | Validar `rtfft-rs` + `rtconv-simd` (`tests/public_api.rs`, `ESP32-C6` guard `<= 81.196 B`) | Zero regressão em FPU-less `esp32c6` e todos os checks CI verdes |
| **H5** | Escalar `f32::mul_add` explícito acelera RV32F / Cortex-M4F sem soft-float | `cargo rustc --target riscv32imafc-unknown-none-elf` / `thumbv7em-none-eabihf` + `llvm-objdump` | `fmadd.s`/`fmsub.s` presentes, `0` `__mulsf3`/`__addsf3`, `SNR > 120 dB` <br>**Bloqueada (2026-12-05):** `f32::mul_add` não existe em `core` (`no_std`: `E0599` no rustc `1.100.1`, MSRV `1.89`), `libm::fmaf` é software fora de aarch64/x86/wasm32 e o Rust não contrai `a*b + c`; logo `fmadd.s`/`vfma.f32` não são emitíveis em Rust seguro estável. O caminho escalar emite FPU HW (`fmul.s`/`fadd.s`, `vmul.f32`/`vadd.f32`) com `0` soft-float (`docs/BENCHMARKS.md`, PR #6). |

---

## Referências

[1] Q. Lu et al., *GFFT: a Task Graph Based Fast Fourier Transform Optimization Framework*, ICPP 2023, pp. 513–523. DOI: `10.1145/3605573.3605587`.
[2] T. Chen et al., *OpenFFT: An Adaptive Tuning Framework for 3D FFT on ARM Multicore CPUs*, ICS 2023, pp. 398–409. DOI: `10.1145/3577193.3593735`.
[3] A. Simek & I. Šimeček, *Design of a modern fast Fourier transform and cache effective bit-reversal algorithm*, IJPEDS 38, 229–248, 2023. DOI: `10.1080/17445760.2023.2179049`.
[4] B. Dupont de Dinechin, J. Hascoët & O. Desrentes, *In-Place Multicore SIMD Fast Fourier Transforms*, IEEE HPEC 2023, pp. 1–6. DOI: `10.1109/HPEC58863.2023.10363536`.
[5] Y. He, A. Podobas & S. Markidis, *Leveraging MLIR for Loop Vectorization and GPU Porting of FFT Libraries*, Euro-Par 2023 Workshops (LNCS 2024), pp. 207–218. DOI: `10.1007/978-3-031-50684-0_16`.
[6] M. Schlemon, M. Schulz & R. Scheiber, *SARComp: High-Performance Algorithms for SAR Processing from FFT Kernels to Matched Filtering*, IEEE HPEC 2025. IEEE `11196685`.
[7] G. Sansone & M. Cococcioni, *Experiments on Speeding Up the Recursive Fast Fourier Transform by Using AVX-512 SIMD Instructions*, ApplePies 2023.
[8] R. Zhang et al., *MoFFT: Matrix-Oriented FFT Optimization Leveraging Outer-Product Operations on ARM SME CPUs*, IEEE TPDS 37, 2659–2675, 2026. DOI: `10.1109/TPDS.2026.3737077`.
[9] M. A. Bergach, *Shortest-Path FFT: Optimal SIMD Instruction Scheduling via Graph Search*, arXiv:2604.04311 (preprint, 2026).
[10] D. Seibel et al., *Performance Evaluation of Fast Fourier Transforms on Emerging RISC-V Hardware with Vector Extension Support*, arXiv:2608.28076 (preprint, 2026).
[11] J. W. Cooley & J. W. Tukey, Math. Comput. 19, 297–301, 1965. DOI: `10.1090/S0025-5718-1965-0178586-1`.
[12] M. Frigo & S. G. Johnson, *FFTW3*, Proc. IEEE 93(2), 216–231, 2005. DOI: `10.1109/JPROC.2004.840301`.
[13] S. G. Johnson & M. Frigo, *Modified Split-Radix FFT*, IEEE TSP 55(1), 111–119, 2007.
[14] D. H. Bailey, *FFTs in External or Hierarchical Memory*, J. Supercomputing 4, 23–35, 1990. DOI: `10.1007/BF00162341`.
[15] D. Takahashi, *Fast Fourier Transform Algorithms for Parallel Computers*, Springer 2019. DOI: `10.1007/978-981-13-9965-7`.
[16] M. Püschel et al., *SPIRAL*, Proc. IEEE 93(2), 232–275, 2005.
[17] P. N. Swarztrauber, *Fast mixed-radix real Fourier transforms*, J. Comput. Phys., 1983 (FFTPACK).
[18] J. Pommier / M. Danóczy et al., *PFFFT* v1.3.2.
[19] Linebender, *Fearless SIMD* `v1.3.0`.
[20] S. Williams, A. Waterman & D. Patterson, *Roofline*, CACM 52(4), 65–76, 2009. DOI: `10.1145/1498765.1498785`.
[21] Arm *Cortex-A78 Core TRM* & Intel *64 and IA-32 Architectures Optimization Reference Manual*.
[22] IEEE Std 754-2019, *Floating-Point Arithmetic*. DOI: `10.1109/IEEESTD.2019.8766229`.
[23] AMD *Software Optimization Guide for AMD Family 19h (Zen 4)*, pub. 57647, 2023.
[24] Espressif *ESP32-P4 TRM* & RISC-V ISA Specification.
[25] Espressif *ESP-DSP Library User Guide*.
[26] Z. Li et al., *Automatic Generation of High-Performance FFT Kernels on Arm and X86 CPUs (AutoFFT)*, IEEE TPDS 31(8), 1925–1941, 2020. DOI: `10.1109/TPDS.2020.2977629`.
[27] Rust 1.89 (`core::slice::as_chunks`) & ABNT NBR 5891:2014.
