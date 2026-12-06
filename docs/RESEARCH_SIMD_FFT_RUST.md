<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# FFT SIMD e Ponto Fixo em Rust Seguro: Revisão de Literatura e Síntese Arquitetural

**Projeto:** `SM-Acoustics/rtfft-rs` (pré-release `0.1.0`, pós-PR #20) | **Data:** 6 de dezembro de 2026

> **Nota de Verificação e Errata (auditoria contínua contra o código real de `rtfft-rs`, `fearless_simd 1.3.0` e literatura primária):**
> 1. **`fearless_simd 1.3.0` confirmado em `generated/neon.rs` (`lines 544–546, 5436–5438`):** tanto `mul_sub_f32x4(a, b, c)` quanto `mul_sub_f64x2(a, b, c)` expandem para `self.mul_add_*(a, b, -c)`, forçando `fneg + fmla` no NEON. A forma `(-x).mul_add(y, acc)` baixa diretamente para `fmul + fmls` no NEON (`0` `fneg` vetoriais) e `vmulps/pd + vfnmadd231ps/pd` no AVX2+FMA. Confirmado no assembly AArch64 NEON pós-PR #20 (`mixed_cfft_f32_simd_in_place` e `mixed_cfft_f64_simd_in_place`: `vec_fneg = 0`, `fmla = 36`, `fmls = 20`).
> 2. **Decomposição exata dos perfis de ROM em `rtfft-rs`:**
>    - `f32` default (`163.616 B` = `159,78125 KiB`): `TW_W1_COS` + `TW_W1_SIN` (`2 × 8188 × 4 = 65.504 B`, `s = 4..=4096`) + `TW_R4_PKT` (`1022 × 24 × 4 = 98.112 B`, `s = 8..=2048`), zero padding.
>    - `f32` `compact-fft-rom`: `16.388 B` (`4097 × 4 B` quarter-wave).
>    - Two-table $\Theta(\sqrt{N})$ até $N = 2^{20}$ (`src/two_table.rs`): `8.200 B` (`f32`) e `16.400 B` (`f64`).
>    - FPU-free ponto fixo: `TWIDDLE_COS_Q31_2048` = `2.052 B` (`513 × 4 B`), `TWIDDLE_COS_Q_2048` = `1.026 B` (`513 × 2 B`), `CORDIC_ATAN_Q62` = `320 B` (`40 × 8 B`).
> 3. **Esclarecimento da tabela A78 (`AoSoA-4` vs `NativeFft` / `pffft`):** `AoSoA-4 v2` venceu `NativeFft` (`pffft` + SoA + `1/N`) em `N = 64` (`189,9` vs `229 ns`, `-17,1%`), `N = 256` (`728,4` vs `784 ns`, `-7,1%`), `N = 4096` (`14.654` vs `14.951 ns`, `-2,0%`) e `N = 16384` (`73.076,5` vs `79.897 ns`, `-8,5%`). O único tamanho com atraso de `+5,9%` frente ao `NativeFft` foi `N = 1024` (`3.240,2` vs `3.061 ns`); os `+14%..+20%` em `N = 256..4096` referem-se a `pffft Ordered` bruto (packed, sem normalização `1/N`).
> 4. **Staged FFT vs Monolítica:** em `f32`, a monolítica usa Stockham out-of-place (`scratch == N`) e a staged usa DIT in-place em `(spec_re, spec_im)` (`scratch == []`), validando equivalência metrológica (`SNR > 120 dB`, não bitwise). Em `q31` e `q15`, monolítica e staged executam os mesmos passos em sequência, sendo **bit-idênticas** por construção.
> 5. **Paridade inicial e fusão de `pass0` (`f32` e `f64` AoSoA):** tanto `rfft_forward_aosoa` (`f32`) quanto `cfft_aosoa_f64` (`f64`, PR #20) fundem `pass0` diretamente no formato two-half `AoSoA<W>` e selecionam a paridade de ping-pong na entrada para eliminar cópias redundantes (`-31,6%` em `CfftF64Plan OOP N = 64` e `-21,8%` em `N = 1024`).
> 6. **Resolução segura de H1 (`Backend::auto_tuned()`, PR #14):** a dicotomia `Level::Avx2` entre AMD Zen 1 (datapath FP de 128 bits, onde AoSoA-8 perde `8..28%`) e núcleos 256 bits completos (EPYC Zen 3/4/5, Xeon, onde AoSoA-8 vence `8..26%`) foi resolvida sob `#![forbid(unsafe_code)]` via micro-probe único em `OnceLock` (`N = 1024`), inspirado no planejamento empírico do FFTW3 [12], além do opt-in estático `--features avx2-wide`.
> 7. **Correções bibliográficas verificadas:** Ref. [4] (Dupont de Dinechin et al., IEEE HPEC 2023) DOI `10.1109/HPEC58863.2023.10363536`; Ref. [26] (AutoFFT, Z. Li et al., *IEEE TPDS* 2020) DOI `10.1109/TPDS.2020.2977629`; Ref. [28] (Johnson & Frigo 2008, *Implementing FFTs in Practice*, cap. 11 de Burrus ed.) arquivada em `arXiv:2602.23525`; Ref. [29] (Franchetti & Püschel, ICASSP 2007) DOI `10.1109/ICASSP.2007.366318`; Ref. [30] (Franchetti & Püschel, CC 2008) DOI `10.1007/978-3-540-78791-4_8`.

---

## Resumo executivo

Este artigo consolida a revisão de literatura primária e as decisões arquiteturais do motor `SM-Acoustics/rtfft-rs` sob as restrições `#![no_std]`, `#![forbid(unsafe_code)]`, zero alocação dinâmica obrigatória (`no_alloc`), isolamento estrito de FPU para microcontroladores inteiros (`q31`/`q15`) e validação metrológica rigorosa (`mpmath` 50 dígitos, Parseval, ABNT NBR 5891:2014 e auditoria automatizada de assembly embarcado).

A arquitetura unificada combina cinco famílias ortogonais de planos estáticos:
1. **Stockham `AoSoA<const W>` (`f32` e `f64`)** com fusão de `pass0`, paridade de ping-pong zero-copy e `TW_R4_PKT` (`f32`) / two-table $\Theta(\sqrt{N})$ (`f64`, até $N = 2^{20}$ via Bailey Four-Step [14, 28]).
2. **Vetorização vertical $I_W \otimes \text{DFT}_r$ (`f32` e `f64`)** para comprimentos 5-smooth ($N = 2^a 3^b 5^c$) com codelets de Winograd Radix-3 e Radix-5 [29, 31].
3. **Ponto fixo FPU-free BFP-32 (`q31`) e BFP-16 (`q15`)** com Radix-4 sobre ROM quarter-wave de `2.052 B` / `1.026 B`, headroom analítico por estágio (Kalliojärvi & Astola [32]) e CORDIC circular inteiro de 40 iterações (`320 B` ROM) quando o denominador não divide `2048`.
4. **Bluestein arbitrário/primo (`f32`/`f64`/`q31`/`q15`)** [33] com redução exata de fase quadrática em `u128` (`(k*k) % (2*N)`), multiplicação espectral de Gauss 3-mul em `i64` [34] e despacho direto da convolução $L \le 2048$ para o motor Radix-4 Q31 com ROM (`4,35×–7,11×` mais rápido que CORDIC).
5. **FFTs separáveis 2D e 3D (`nd`)** com transposições *L1d-tiled* (`W×W` SIMD in-register [30] e `16×16` inteiras sem buffer de stack), `OutputLayout::Transposed` (FlashFFTConv [35], eliminando 50% das transposições globais) e expoentes BFP por lápis com realinhamento ortogonal (Hybrid BFP, Drumond et al. [36]).

**Estado da evidência:** `[D]` dedução matemática/modelo explícito; `[L]` evidência de literatura primária ou manual; `[P]` dado medido no projeto; `[H]` hipótese analítica a validar em silício.

### Matriz de arquitetura por ISA (`[P]` / `[H]`)

`W` = lanes `f32`; `KB` = blocos vetoriais simultaneamente vivos. `R4/R8` = radix misto; `V` = real vertical; `B` = cache-blocked / Four-Step; `I` = in-place; `P` = `TW_R4_PKT`; `Q` = quarter-wave (`16.388 B` `f32`, `2.052 B` `q31`, `1.026 B` `q15`); `2T` = two-table $\Theta(\sqrt{N})$.

| ISA / Alvo | `W` (`f32`/`f64`) | `N = 64–256` | `N = 512–16384` | `N = 2^15..2^20` | KB / ROM |
|---|---:|---|---|---|---|
| ARM64 NEON (A78 / Kryo 460) | `4 / 2` | R4/R8 AoSoA-4/2 `[P]` | AoSoA-4/2 `P` / `2T` `[P]` | Bailey Four-Step + `4×4`/`2×2` `[P]` | `1` / `P` ou `2T` |
| x86-64 SSE4.2 | `4 / 2` | R4/R8 AoSoA-4/2 `[P]` | AoSoA-4/2 `P` / `2T` `[P]` | Bailey Four-Step `[P]` | `1` / `P` ou `2T` |
| x86-64 AVX2+FMA (Zen 1 vs Zen 3+/Xeon) | `4` ou `8 / 4` | AoSoA-4 + FMA `[P]` | `auto_tuned()`: AoSoA-4 (Zen 1) vs AoSoA-8 (256b) `[P]` | Bailey Four-Step + `8×8`/`4×4` `[P]` | `1` (evitar `KB=4`) / `P` ou `2T` |
| x86-64 AVX-512 | `16 / 8` | SoA-16 / AoSoA-8 `[P]` | SoA-16 (`f32`) / AoSoA-8 (`f64`) `[P]` | Bailey Four-Step `[P]` | `1` / `P` ou `2T` |
| WASM SIMD128 | `4 / 2` | R4 AoSoA-4/2 `[H]` | R4 AoSoA-4/2 `[H]` | Four-Step `[H]` | `1` / `P` ou `Q` |
| ESP32-P4 RV32F / Cortex-M4F/M7 | `1 / —` | I R2/R4 escalar `[P]` | I R4 escalar `[P]` | — | `1` / `Q` (`16.388 B`) |
| ESP32-C6 (`riscv32imac`) / Cortex-M0 (`thumbv6m`) | inteiro `q31`/`q15` | R4 BFP-32 / R2 BFP-16 `[P]` | R4 BFP-32 (`N <= 2048`) `[P]` | — | `0` float / `Q` (`2.052`/`1.026 B`) |

---

## 1. Corpus recente prioritário (2022–2026)

| Ref. | Evidência recuperada | Transferibilidade para `rtfft-rs` |
|---|---|---|
| [1] GFFT (ICPP 2023) | Grafo de tarefas e decomposição recursiva evitando loads estridados (1,17× FFTW Xeon, 1,18× AOCL-FFTW EPYC single-thread) | Alta para planejamento; não extrapolar speedup numérico |
| [2] OpenFFT (ICS 2023) | Busca 1D sensível a cache e tiling em ARM (3D multicore) | Moderada (3D/multicore != RFFT 1D) |
| [3] Simek & Šimeček (2023) | Vetorização 256/512b e bit-reversal cache-aware | Alta para alternativas x86 / staged DIT |
| [4] Dupont de Dinechin et al. (HPEC 2023) | Lane-slicing in-place com partição de amostras e recorrências de twiddle | Moderada (recorrência precisa de reancoragem para `> 120 dB`) |
| [5] He et al. (Euro-Par 2024) | FFTc/MLIR: layout explícito e geração de codelets | Alta para desenho de codelets portáveis |
| [6] SARComp (HPEC 2025) | Integração FFT com pipeline DSP vetorial | Moderada (domínio SAR) |
| [7] Sansone & Cococcioni (2023) | Armazenamento e AVX-512 em FFT recursiva | Moderada |
| [8] MoFFT (IEEE TPDS 2026) | Geração automática para ARM SME | Indireta (A78 não possui SME) |
| [9] Bergach (arXiv 2026, preprint) | Shortest-Path FFT: sequência de radices sensível ao estado de cache no Apple M1 | Hipótese promissora (H7) |
| [10] Seibel et al. (arXiv 2026, preprint) | FFT em RVV 1.0 (`juFFTe`) | Não transfere ao RV32F escalar do ESP32-P4 |
| [35] FlashFFTConv (ICLR 2024) | Decomposição Monarch, fusão em SRAM e omissão de transposições redundantes em convolução espectral | **Aplicada (`[P]`):** `OutputLayout::Transposed` em 2D (`src/nd/`) corta 50% das transposições globais |

---

## 2. Eixos 1–3 — Formalismo de Kronecker, `AoSoA<const W>`, Cache e Registradores

- **Fatoração de Kronecker (`[D]`):** para $N = m n$, entrada $a + m b$, saída $d + n c$:
  $$F_{mn} = (F_m \otimes I_n)\, D_{m,n}\, (I_m \otimes F_n)\, L^{mn}_m, \qquad L^{mn}_m: x[a + m b] \mapsto y[a n + b], \qquad D_{m,n}[a n + d] = e^{-2\pi i a d / (mn)}.$$
- **Roofline hierárquico (`[D]`):** $OI_h = F/B_h$ [20]; para $N = 16384$ ($M = 8192$, $R4^5 R8$, $p = 6$ passes), $F \approx 532.480$ FLOPs e $8 N p = 786.432\text{ B}$ lógicos ($OI \approx 0,677\text{ FLOP/B}$ antes de twiddles e I/O). Borboleta Radix-4 não trivial = 34 FLOPs (28 instruções vetoriais FMA: 16 add/sub + 6 mul + 6 FMA).
- **Layout `AoSoA<const W>` (`[D]`):** $q = \lfloor j/W \rfloor$, $l = j \bmod W$, $\text{re} = 2Wq + l$, $\text{im} = 2Wq + W + l$ (`32 / 64 / 128 B` para `f32` $W = 4/8/16$; `32 / 64 / 128 B` para `f64` $W = 2/4/8$), bijeção exata sem padding.
- **Associatividade L1d (`[L]`):**
  - Cortex-A76/A78: 64 KiB, 4-way, 64 B $\to$ 256 sets, período **16 KiB** [21].
  - AMD Zen 1 (`znver1`): 32 KiB, 8-way, 64 B $\to$ 64 sets, período **4 KiB** (com datapath FP de 128 bits).
  - AMD Zen 4: 32 KiB, 8-way, 64 B $\to$ 64 sets [23].
  - Intel Golden Cove: 48 KiB, 12-way, 64 B $\to$ 64 sets [21].
- **Orçamento de registradores (`[D]`):** R2 `8`, R4 `12` (sob demanda) / `16` (preload), R8 `20` (sob demanda) / `32` (preload). Em AVX2 (16 YMM), `KB = 4` ou `KB = 2` com 6 TW excede os 16 registradores e causa spills — usar `KB = 1` com `TW_R4_PKT` (permitindo *memory operand folding* `vfmadd231ps ymm, ymm, [mem]`).

---

## 3. Eixos 4–7 — Twiddles, Safe Rust, NEON Codegen e MCU Escalar

| Perfil ROM (`rtfft-rs`) | Footprint exato | Uso e garantia |
|---|---:|---|
| `compact-fft-rom` (`f32`) | **16.388 B** (`16,004 KiB`) | 4097 `f32` quarter-wave; obrigatório para MCUs FPU restritos em Flash |
| Default `f32` (`W1` + `TW_R4_PKT`) | **163.616 B** (`159,781 KiB`) | `W1` (`65.504 B`) + `TW_R4_PKT` (`98.112 B`, `s = 8..=2048`); 1 ponteiro, `3× ldp q`, zero síntese de $W^3$ |
| Two-table `f32` / `f64` (`2T`) | **8.200 B** / **16.400 B** | Síntese $\Theta(\sqrt{N})$ [28] para $2 \le N \le 2^{20}$ com erro limitado $\le 2\text{ ulp}$ independente de $N$ |
| `q31` (`TWIDDLE_COS_Q31_2048`) | **2.052 B** (`2,004 KiB`) | Quarter-wave Q1.31 (`513 × i32`), compartilhada por RFFT, CFFT, mixed-radix ($d \mid 2048$) e Bluestein ($L \le 2048$) |
| `q15` (`TWIDDLE_COS_Q_2048`) | **1.026 B** (`1,002 KiB`) | Quarter-wave Q1.15 (`513 × i16`), isolamento total sem símbolos `q31`/`f32`/`f64` |
| CORDIC (`CORDIC_ATAN_Q62`) | **320 B** (`40 × i64`) | Ângulos racionais arbitrários FPU-free (`<= 1 LSB` em Q1.31, `> 186 dB`) |

- **Recorrência trigonométrica:** erro acumulado $|\delta_j| \lesssim j c u$ (`~2,44e-4` em `j = 1024`) viola `SNR > 120 dB` (`< 1e-6`) — rejeitada sem reancoragem [22, 28].
- **Elisão real de bounds checks em Rust 1.89 (`#![forbid(unsafe_code)]`):** auditorias pós-PR #19 comprovaram que `chunks_exact_mut(l)` dentro do loop interno introduz divisão inteira `udiv` por borboleta, e `.get()`/`.get_mut()` em índices dinâmicos gera ~16 branches redundantes. O padrão verificado em `rtfft-rs` combina `split_at_checked` / `split_at_mut_checked` (sem `udiv`), `chunks_exact(l)` + `as_chunks::<W>()` e `(-x).mul_add(y, acc)`, atingindo **`0` edges de pânico**, **`0` `fneg` vetoriais** e **`0` `.get()`** nos loops internos.
- **ESP32-P4 (`riscv32imafc`) e Cortex-M4F/M7:** PIE (`xespv`) é inteiro; `f32::mul_add` inexiste em `core` (`no_std`, MSRV 1.89), logo o caminho escalar emite FPU HW (`fmul.s`/`fadd.s`, `vmul.f32`/`vadd.f32`) com `0` chamadas soft-float (`docs/BENCHMARKS.md`, §4.1).

---

## 4. FFTs `f64`, Síntese Two-Table $\Theta(\sqrt{N})$, Bailey Four-Step e Transposições In-Register

Para tamanhos grandes ($N$ até $2^{20} = 1.048.576$) e aplicações científicas em `binary64` (`f64`, $\varepsilon = 2^{-52} \approx 2{,}22 \times 10^{-16}$), três pilares clássicos da literatura resolvem simultaneamente o orçamento de ROM, a hierarquia de cache e o custo de permutações:

1. **Síntese Two-Table $\Theta(\sqrt{N})$ (Johnson & Frigo 2008 [28]):** em vez de armazenar $O(N)$ twiddles (que consumiria `16 MiB` em `f64` para $N = 2^{20}$) ou usar recorrências instáveis, decompõe-se o índice de primeiro quadrante $r \in [0, 2^{18})$ em $r = 512 a + b$ ($a \in [0, 512]$, $b \in [0, 512)$), obtendo $W_{2^{20}}^r = W_{2^{20}}^{512 a} \cdot W_{2^{20}}^b$ em no máximo uma multiplicação complexa (`0` multiplicações para $N \le 2048$, onde $b = 0$). O erro permanece estritamente $\le 2\text{ ulp}$ para todo $N \le 2^{20}$ com apenas **`16.400 B`** de ROM (`f64`) e **`8.200 B`** (`f32`), viabilizando `SNR > 290 dB` contra o oráculo `mpmath` de 50 dígitos.
2. **Algoritmo Four-Step de Bailey (1990 [14]):** para $N = N_1 N_2 > 16.384$ ($N_1 \approx N_2 \approx \sqrt{N}$), a DFT 1D é reescrita como matriz $N_1 \times N_2$ em memória hierárquica: (i) $N_2$ FFTs de comprimento $N_1$ em colunas (após transposição contígua), (ii) multiplicação pelos fatores twiddle $W_N^{\pm r c}$ fundida à transposição de volta (`transpose_twiddle`), (iii) $N_1$ FFTs de comprimento $N_2$ em linhas, e (iv) transposição final. Ao contrário do Six-Step [14], o Four-Step minimiza transposições globais e mantém cada sub-FFT integralmente residente em cache L1/L2.
3. **Permutações SIMD In-Register e Tiling L1d (Franchetti & Püschel, CC 2008 [30]):** transposições de stride $L^{mn}_m$ obedecem às identidades fatoradas:
   $$L^{kmn}_n = (L^{kn}_n \otimes I_m)(I_k \otimes L^{mn}_n), \qquad L^{kmn}_{km} = (I_k \otimes L^{mn}_m)(L^{kn}_k \otimes I_m).$$
   Em `src/transpose/`, matrizes grandes são particionadas em blocos *L1d-tiled* (`TILE = 32` em `f32`, `TILE = 16` em `f64`/`i32`), com micro-transposições in-register $W \times W$ via `zip_low`/`zip_high` (8 shuffles em $4 \times 4$, 24 em $8 \times 8$, 2 em $2 \times 2$), evitando gathers escalares e conflitos de associatividade de cache.
4. **Fusão de `pass0` e Paridade de Ping-Pong em `AoSoA<W>` (`f64`, `[P]`):** no `CfftF64Plan` out-of-place (`src/f64_fft/aosoa.rs`), o número de passes intermediários `num_mid = ((log2(N) - log2(s_init)) / 2) - 1` determina o buffer inicial (`(num_mid & 1) == 1 => out`, caso contrário `scratch`). Combinado à escrita direta de `pass0_r4_to_aosoa_f64` / `pass0_r8_to_aosoa_f64` / `stage_r4_s4_soa_to_aosoa8_f64`, isso elimina completamente `pack_soa_to_aosoa` e a cópia final `sc_lo.copy_from_slice` ($32 N\text{ B}$ economizados por chamada), reduzindo a latência em até `-31,6%` (`N = 64`) e `-21,8%` (`N = 1024`) no Cortex-A78.

---

## 5. Mixed-Radix 5-Smooth ($2^a 3^b 5^c$), Vetorização Vertical e Ponto Fixo FPU-Free

1. **Vetorização Vertical $I_W \otimes \text{DFT}_r$ (Franchetti & Püschel, ICASSP 2007 [29]):** para comprimentos não-potência-de-2 ($N = 2^a 3^b 5^c$, como quadros de áudio de `10 ms` a `48 kHz`, $N = 480$, ou `30 ms`, $N = 1440$), cada estágio Stockham de comprimento acumulado $l \ge W$ aplica a borboleta $\text{DFT}_r$ em paralelo vertical sobre $W$ lanes contíguos $p \dots p+W-1$, com `0` shuffles intra-registrador. Os codelets base Radix-3 e Radix-5 seguem a fatoração de Winograd [31]:
   - **Radix-3:** $t_1 = x_1 + x_2$, $m_1 = x_0 - \tfrac{1}{2} t_1$, $m_2 = \pm \tfrac{\sqrt{3}}{2}(x_1 - x_2)$, $y_0 = x_0 + t_1$, $y_{1,2} = m_1 \pm i m_2$ (`(-0.5).mul_add(t1, x0)` no NEON).
   - **Radix-5:** $t_{1,3} = x_1 \pm x_4$, $t_{2,4} = x_2 \pm x_3$, $t_5 = t_1 + t_2$, $m_0 = x_0 - \tfrac{1}{4} t_5$, $m_1 = \tfrac{\sqrt{5}}{4}(t_1 - t_2)$, $q_1 = s_{51} t_3 + s_{52} t_4$, $q_2 = s_{52} t_3 - s_{51} t_4$ com $s_{51} = \sin(2\pi/5)$ e $s_{52} = \sin(4\pi/5)$ (`(-s51).mul_add(t4, s52 * t3)` no NEON, `0` `fneg`).
   - **RFFT real par e ímpar:** para $N$ par utiliza-se empacotamento real de Sorensen et al. [37] em CFFT de tamanho $N/2$; para $N$ ímpar (e.g., $N = 15, 45, 135$) executa-se CFFT real-input de tamanho $N$ aproveitando simetria Hermitiana.
2. **Orçamento de Headroom BFP-32 por Radix (Kalliojärvi & Astola 1996 [32]):** em aritmética inteira Q1.31 sem saturação silenciosa, uma borboleta Radix-$r$ DIT com $r - 1$ rotações complexas tem ganho máximo por componente $G_r = 1 + (r - 1)\sqrt{2}$:
   - Radix-2: $G_2 = 1 + \sqrt{2} \approx 2{,}414 \implies |v| < 2^{29}$ (`RADIX2_LIMIT_BITS = 29`, pico $\le 1{,}296 \times 10^9 < 2^{31}-1$).
   - Radix-3: $G_3 = 1 + 2\sqrt{2} \approx 3{,}828 \implies |v| < 2^{28}$ (`RADIX3_LIMIT_BITS = 28`, pico $\le 1{,}028 \times 10^9 < 2^{31}-1$).
   - Radix-4: $G_4 = 1 + 3\sqrt{2} \approx 5{,}243 \implies |v| < 2^{28}$ (ou teto exato `RADIX4_SAFE_PEAK = 409_600_000` no kernel dedicado `q31::radix4`, pico $\le 2{,}147 \times 10^9 < 2^{31}-1$).
   - Radix-5: $G_5 = 1 + 4\sqrt{2} \approx 6{,}657 \implies |v| < 2^{27}$ (`RADIX5_LIMIT_BITS = 27`, pico $\le 8{,}935 \times 10^8 < 2^{31}-1$).
3. **Síntese Trigonométrica Inteira vs ROM (`twiddle_q31_fast`):** para denominadores $d \mid 2048$, o lookup usa diretamente `TWIDDLE_COS_Q31_2048` (`0` divisões, `0 B` ROM extra); para fatores com `3` ou `5`, o CORDIC circular de 40 iterações em `i64` (`Q2.60` + `CORDIC_ATAN_Q62` de `320 B` em `Q0.62`, precedido de divisão inteira restauradora de 64 bits `phase_u64_rational`) alcança erro $\le 1\text{ LSB}$ em Q1.31 (`> 186 dB`) sem nenhuma instrução de ponto flutuante nem `__udivti3`. A normalização inversa $1/N = 2^{-a} / M_{\text{ímpar}}$ usa recíproco restaurador de 63 bits (`recip_q62`, erro relativo $< 0{,}5 \cdot 2^{-62} \leftrightarrow > 370\text{ dB}$) seguido de único arredondamento RNE (`round_shift_even_i128`) com saturação simétrica em $\pm(2^{31}-1)$ ou $\pm(2^{15}-1)$.

---

## 6. Bluestein Arbitrário/Primo, Gauss 3-Mul e FFTs 2D/3D com Hybrid BFP

1. **Algoritmo Chirp-Z de Bluestein (1970 [33]):** usando a identidade $n k = \tfrac{1}{2}(n^2 + k^2 - (k - n)^2)$, qualquer DFT de comprimento arbitrário ou primo $N$ reduz-se a uma convolução circular de comprimento potência de 2 $L \ge 2N - 1$:
   $$X[k] = W_N^{k^2/2} \sum_{n=0}^{N-1} \left(x[n]\, W_N^{n^2/2}\right) W_N^{-(k-n)^2/2}.$$
   Para evitar perda catastrófica de precisão em $k^2$ para $N$ grande, `rtfft` reduz a fase exatamente em aritmética inteira de 128 bits: `(k as u128 * k as u128) % (2 * N as u128)`. No motor de ponto fixo (`src/bluestein/bfp_core.rs`), como $L$ é sempre potência de 2, o PR #20 despacha $4 \le L \le 2048$ diretamente para `cfft_q31_unnormalized_in_place` (Radix-4 sobre a ROM `2.052 B`), acelerando `Q31BluesteinPlan` e `Q15BluesteinPlan` em **`4,29×–7,11×`** com `0 B` de ROM adicional.
2. **Multiplicação Complexa de Gauss (3-mul) em `i64` (Zlateski et al. 2018 [34]):** na convolução espectral $C[m] = A[m] \cdot B[m]$, a forma de Gauss:
   $$k_1 = b_r (a_r + a_i), \quad k_2 = a_r (b_i - b_r), \quad k_3 = a_i (b_r + b_i), \quad \operatorname{Re}(C) = k_1 - k_3, \quad \operatorname{Im}(C) = k_1 + k_2$$
   reduz em 25% o número de multiplicações $32 \times 32 \to 64$ bits. Sob headroom de 1 bit (`|a|, |b| < 2^30`, garantido por `clamp_headroom(..., 30)`), $|k_1|, |k_2|, |k_3| < 2^{61} < 2^{63}-1$, tornando a 3-mul em `i64` **algebricamente bit-idêntica** à 4-mul antes do único shift RNE `>> 31` (sem o problema de perda de cancelamento em ponto flutuante discutido em [34]).
3. **FFTs 2D/3D com Hybrid BFP por Lápis (Drumond et al., NeurIPS 2018 [36]) e `OutputLayout::Transposed` (FlashFFTConv, ICLR 2024 [35]):** em transformadas 2D/3D de ponto fixo, um único expoente BFP global colapsaria a SNR de linhas silenciosas na presença de um pico espacial localizado (`+60 dB`). Seguindo [36], `Q31Fft2dPlan`/`Q15Fft2dPlan` e `Q31Fft3dPlan`/`Q15Fft3dPlan` mantêm **um expoente por lápis** e executam realinhamento ortogonal (`align_pencil_to_shared_exp` para `max_eff - 27`) ao transpor de linhas para colunas, mantendo **`SNR > 140 dB`** nos lápis silenciosos mesmo sob um outlier espacial de `+60 dB`. Com a substituição da transposição escalar por `transpose_tiled_i32_pair` (`16×16`, `4 KiB` em L1d, `0 B` de stack) e o reuso da ROM Q1.31 no PR #20, `Q31Fft2dPlan` acelerou **`11,55×`** em `32×32` e **`12,21×`** em `64×64`.

---

## 7. Metrologia (`mpmath` 50 dígitos), Auditoria Embarcada em CI e Resultados Pós-PR #20

### 7.1 Oráculo de Precisão Arbitrária e Pisos Numéricos (`[P]`)

Para evitar validação circular de `f64` contra DFT ingênua em `f64`, o repositório gera golden vectors offline com `mpmath` (`mp.dps = 50`, $\approx 166$ bits) via `scripts/gen_f64_golden.py` (`N = 64, 480, 1009, 1024, 4096`, `2D 16×15`, `3D 8×6×5`) e utiliza soma compensada de Neumaier nos oráculos dinâmicos em Rust.

| Motor | Oráculo / Domínio | Piso exigido (`G2`) | Status (`[P]`) |
|---|---|---|---|
| `f64` pow2 / mixed / 2D / 3D | `mpmath` 50 dígitos + Neumaier | `SNR > 290 dB`, Parseval `< 1e-13` | PASS (`> 300 dB`) |
| `f64` Bluestein (primos) | `mpmath` 50 dígitos (`N = 1009`) | `SNR > 275 dB`, Parseval `< 1e-13` | PASS (`> 290 dB`) |
| `f32` pow2 / mixed / Bluestein / 2D / 3D | DFT `f64` | `SNR > 120 dB`, Parseval `< 1e-5` | PASS |
| `q31` pow2 / mixed / Bluestein / 2D / 3D | DFT `f64` (`0 dBFS` e `-60 dBFS`) | `SNR > 140 dB` (`> 157 dB` pow2), `0` wrap | PASS (`160,7–164,2 dB` pow2) |
| `q15` pow2 / mixed / Bluestein / 2D / 3D | `DFT_f64(x_i16)` (`0` / `-40` / `+6 dBFS`) | Fwd `>= 75/72 dB`, RT `>= 72/80 dB`, RMS `<= 2 LSB` | PASS |

### 7.2 Auditoria Automatizada de Assembly Embarcado (`scripts/check-embedded-asm.py`, `[P]`)

Integrada ao job `nostd` do `.github/workflows/ci.yml`, mede diretamente no assembly `.s` emitido:
- **Zero símbolos soft-float/FPU** (`__aeabi_f*`, `__aeabi_d*`, `__mulsf3`, `__addsf3`, `fearless_simd`, `f32`, `f64`) em `riscv32imac-unknown-none-elf` e `thumbv6m-none-eabi` (`q31` e `q15`).
- **Zero edges de pânico/bounds-check** em todos os kernels quentes (`stage_radix*`, `stage_r*`, `radix4_pass`, `bfp_stage`, `untangle`, `tangle`, `gauss_3mul`, `exec_bluestein`, `forward_2d_bfp32_core`, `inverse_2d_bfp32_core`).
- **Frame real de stack `<= 512 B`** (`addi sp, sp, -N` em RISC-V, `sub sp, #N` + `push` em Thumb): medido em CI (`riscv32imac`: `<= 320 B`; `thumbv6m`: `<= 488 B`, exceto os dois wrappers legados documentados `rfft_q15_bfp`/`irfft_q15_bfp` com buffer de stack `[0i32; 512]`).

### 7.3 Comparativo Medido Antes vs Depois do PR #20 (ARM64 Cortex-A78 `cpu7`, `taskset 80`, ABNT NBR 5891:2014)

Medições `HOST_TESTED` em `aarch64-linux-android` (`rustc 1.100.1`, LLVM 21.1.8, 15 rodadas, **mínimo `fwd + inv` em `ns/call`**):

| Kernel / Tamanho | Pré-PR #20 (`adbd6591`) | Pós-PR #20 (`fix/audit-hardening`) | Razão / Variação | Evidência de Assembly (NEON) |
|---|---:|---:|---:|---|
| `MixedCfftF32Plan` `N = 480` | 31.949,5 ns | **31.602,8 ns** | 1,01× (`-1,1%`) | `vec_fneg`: `56 → 0`; `fmls`: `0 → 20` |
| `MixedCfftF64Plan` `N = 480` | 35.875,0 ns | **35.311,9 ns** | 1,02× (`-1,6%`) | `vec_fneg`: `34 → 0`; `fmls`: `0 → 20` |
| `Q31MixedCfftPlan` `N = 480` | 336.288,5 ns | **315.522,8 ns** | 1,07× (`-6,2%`) | `0` `.get()`, `0` panics, ROM `2.052 B` |
| `Q31MixedCfftPlan` `N = 1440` | 1.063.038,5 ns | **1.026.640,6 ns** | 1,04× (`-3,4%`) | `0` `.get()`, `0` panics |
| `Q31BluesteinPlan` `N = 127` (`L = 256`) | 337.043,3 ns | **47.601,0 ns** | **7,08×** (`-85,9%`) | `exec_bluestein`: `5 → 0` panics; R4 ROM |
| `Q31BluesteinPlan` `N = 499` (`L = 1024`) | 1.451.052,9 ns | **299.947,1 ns** | **4,84×** (`-79,3%`) | R4 ROM `2.052 B` (`0 B` extra) |
| `Q31BluesteinPlan` `N = 1009` (`L = 2048`) | 2.968.615,4 ns | **681.697,1 ns** | **4,35×** (`-77,0%`) | R4 ROM `2.052 B` (`0 B` extra) |
| `Q15BluesteinPlan` `N = 127` (`L = 256`) | 337.905,0 ns | **47.514,4 ns** | **7,11×** (`-85,9%`) | `SNR >= 75/72 dB` mantido |
| `Q15BluesteinPlan` `N = 499` (`L = 1024`) | 1.456.057,7 ns | **300.091,4 ns** | **4,85×** (`-79,4%`) | `SNR >= 75/72 dB` mantido |
| `Q15BluesteinPlan` `N = 1009` (`L = 2048`) | 2.975.307,7 ns | **692.735,6 ns** | **4,29×** (`-76,7%`) | `SNR >= 75/72 dB` mantido |
| `CfftF64Plan OOP` `N = 64` | 1.140,9 ns | **780,9 ns** | **1,46×** (`-31,6%`) | `pass0` fundido + paridade ping-pong |
| `CfftF64Plan OOP` `N = 256` | 4.032,8 ns | **3.723,3 ns** | **1,08×** (`-7,7%`) | `0` `pack_soa_to_aosoa` |
| `CfftF64Plan OOP` `N = 1024` | 22.981,7 ns | **17.962,4 ns** | **1,28×** (`-21,8%`) | `0` `copy_from_slice` final |
| `CfftF64Plan OOP` `N = 4096` | 104.957,9 ns | **97.101,0 ns** | **1,08×** (`-7,5%`) | `SNR > 300 dB` (`mpmath` 50 dígitos) |
| `Q31Fft2dPlan` `32×32` | 1.046.663,5 ns | **90.634,6 ns** | **11,55×** (`-91,3%`) | `forward/inverse_2d`: `20/23 → 0` panics |
| `Q31Fft2dPlan` `64×64` | 4.756.269,2 ns | **389.538,5 ns** | **12,21×** (`-91,8%`) | L1d-tiled `16×16` (`0 B` stack tile) |

---

## 8. Roadmap Falsificável para `rtfft-rs`

| ID | Hipótese | Experimento isolado | Estado / Critério |
|---|---|---|---|
| **H1** | `AoSoA-8` em AVX2 acelera núcleos 256b completos sem regredir Zen 1 | `aosoa8_ab` + `Backend::auto_tuned()` (`OnceLock` `N = 1024`) + `--features avx2-wide` | **RESOLVIDA (PR #7 + PR #14):** `AoSoA-8` vence `8..26%` em EPYC/Xeon e perde `9..28%` em Zen 1; `Backend::auto_tuned()` seleciona automaticamente em runtime seguro sem CPUID. |
| **H2** | FFT real nativa 4-way vertical (`radf4`/`radb4`) fecha o último gap de `+5,9%` em `N = 1024` no A78 | Protótipo seguro `radf4`/`radb4` sob mesmo contrato (SoA + `1/N`, `scratch == N`) vs `AoSoA-4 v2` e `NativeFft` | Em aberto: `>= 5%` ganho em `N = 512..2048` com IC95%, zero regressão `> 3%` nos demais `N` |
| **H3** | `fearless_simd 1.3.0` `slide::<1>` / `slide::<3>` / `reverse()` iguala ou melhora `r2c_untangle` e `c2r_preprocess` | Troca isolada + `llvm-objdump` + `taskset 80` no A78 | Em aberto: `<=` instruções e `<=` latência em `N = 64..16384` |
| **H4** | Perfil de ROM modular preservando `compact-fft-rom` (`16.388 B`) e isolamento FPU-less | Validar `rtfft-rs` + `rtconv-simd` + CI `check-embedded-asm.py` | **CONCLUÍDA (PR #11–#20):** isolamento verificado em `riscv32imac` e `thumbv6m` (`0` soft-float, `<= 512 B` stack). |
| **H5** | Escalar `f32::mul_add` explícito acelera RV32F / Cortex-M4F sem soft-float | `cargo rustc --target riscv32imafc-unknown-none-elf` / `thumbv7em-none-eabihf` + `llvm-objdump` | **BLOQUEADA (rustc 1.100.1 / MSRV 1.89):** `f32::mul_add` inexiste em `core` (`no_std`), `libm::fmaf` é software fora de aarch64/x86/wasm32 e Rust não contrai `a*b + c`; caminho escalar emite FPU HW com `0` soft-float (`docs/BENCHMARKS.md`, §4.1). |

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
[11] J. W. Cooley & J. W. Tukey, *An Algorithm for the Machine Calculation of Complex Fourier Series*, Math. Comput. 19, 297–301, 1965. DOI: `10.1090/S0025-5718-1965-0178586-1`.
[12] M. Frigo & S. G. Johnson, *The Design and Implementation of FFTW3*, Proc. IEEE 93(2), 216–231, 2005. DOI: `10.1109/JPROC.2004.840301`.
[13] S. G. Johnson & M. Frigo, *A Modified Split-Radix FFT with Fewer Arithmetic Operations*, IEEE Trans. Signal Process. 55(1), 111–119, 2007. DOI: `10.1109/TSP.2006.882087`.
[14] D. H. Bailey, *FFTs in External or Hierarchical Memory*, J. Supercomputing 4(1), 23–35, 1990. DOI: `10.1007/BF00162341`.
[15] D. Takahashi, *Fast Fourier Transform Algorithms for Parallel Computers*, Springer 2019. DOI: `10.1007/978-981-13-9965-7`.
[16] M. Püschel et al., *SPIRAL: Code Generation for DSP Transforms*, Proc. IEEE 93(2), 232–275, 2005. DOI: `10.1109/JPROC.2004.840306`.
[17] P. N. Swarztrauber, *Fast mixed-radix real Fourier transforms*, J. Comput. Phys. 52, 1983 (FFTPACK).
[18] J. Pommier / M. Danóczy et al., *PFFFT* v1.3.2.
[19] Linebender, *Fearless SIMD* `v1.3.0` (`generated/neon.rs`, `generated/avx2.rs`).
[20] S. Williams, A. Waterman & D. Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 52(4), 65–76, 2009. DOI: `10.1145/1498765.1498785`.
[21] Arm *Cortex-A78 Core TRM* & Intel *64 and IA-32 Architectures Optimization Reference Manual*.
[22] IEEE Std 754-2019, *Floating-Point Arithmetic*. DOI: `10.1109/IEEESTD.2019.8766229`.
[23] AMD *Software Optimization Guide for AMD Family 19h (Zen 4)*, pub. 57647, 2023.
[24] Espressif *ESP32-P4 TRM* & RISC-V ISA Specification.
[25] Espressif *ESP-DSP Library User Guide*.
[26] Z. Li et al., *Automatic Generation of High-Performance FFT Kernels on Arm and X86 CPUs (AutoFFT)*, IEEE TPDS 31(8), 1925–1941, 2020. DOI: `10.1109/TPDS.2020.2977629`.
[27] Rust 1.89 (`core::slice::as_chunks`, `split_at_checked`) & ABNT NBR 5891:2014 (*Regras de arredondamento na numeração decimal*).
[28] S. G. Johnson & M. Frigo, *Implementing FFTs in Practice*, in *Fast Fourier Transforms* (C. S. Burrus, ed.), ch. 11, Rice Univ.: Connexions, 2008 (`arXiv:2602.23525`).
[29] F. Franchetti & M. Püschel, *SIMD Vectorization of Non-Two-Power Sized FFTs*, Proc. IEEE ICASSP 2007, pp. II-17–II-20. DOI: `10.1109/ICASSP.2007.366318`.
[30] F. Franchetti & M. Püschel, *Generating SIMD Vectorized Permutations*, Compiler Construction (CC 2008), LNCS 4959, pp. 116–131, Springer 2008. DOI: `10.1007/978-3-540-78791-4_8`.
[31] S. Winograd, *On Computing the Discrete Fourier Transform*, Math. Comput. 32(141), 175–199, 1978. DOI: `10.1090/S0025-5718-1978-0468306-4`.
[32] K. Kalliojärvi & J. Astola, *Roundoff Errors in Block-Floating-Point Systems*, IEEE Trans. Signal Process. 44(4), 783–790, 1996. DOI: `10.1109/78.492531`.
[33] L. I. Bluestein, *A Linear Filtering Approach to the Computation of Discrete Fourier Transform*, IEEE Trans. Audio Electroacoust. 18(4), 451–455, 1970. DOI: `10.1109/TAU.1970.1162132`.
[34] A. Zlateski, Z. Jia, K. Li & F. Durand, *FFT Convolutions are Faster than Winograd on Modern CPUs, Here is Why*, arXiv:1809.07851, 2018.
[35] D. Y. Fu, H. Kumbong, E. Nguyen & C. Ré, *FlashFFTConv: Efficient Convolutions for Long Sequences with Tensor Cores*, ICLR 2024 (`arXiv:2311.05908`).
[36] M. Drumond, T. Lin, M. Jaggi & B. Falsafi, *Training DNNs with Hybrid Block Floating Point*, NeurIPS 2018 (`arXiv:1804.01526`).
[37] H. V. Sorensen, D. L. Jones, M. T. Heideman & C. S. Burrus, *Real-Valued Fast Fourier Transform Algorithms*, IEEE Trans. ASSP 35(6), 849–863, 1987. DOI: `10.1109/TASSP.1987.1165220`.
