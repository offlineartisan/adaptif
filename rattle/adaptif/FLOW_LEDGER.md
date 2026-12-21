# Rattle DSP Flow Ledger — `adaptif`

- **Upstream:** `bglid/adaptif` (v0.1.2-alpha.1, commit `7262d25ed13706e9071725d7be6e777eb4fa2a23`), MIT OR Apache-2.0
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen f32/f64 upstream baselines for LMS, NLMS, and RLS in Sample and Block modes).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: adaptif](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aoracle-adaptif-1))
- **Fixtures:** 6 cases (`sysid`, `sysid_block4`, `silence`, `impulse`, `extreme`, `long`), 22 inputs + 108 goldens (`f32`/`f64`, LMS/NLMS/RLS), 131 verified SHA-256 entries under `dsp_flow/adaptif/oracle/`.
- **Sanity:** `0` NaN/Inf across all outputs; RLS inverse-covariance shadow verified at `0 ULP` parity, symmetric, and Cholesky PSD.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: adaptif](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Ab2f74308-359c-4c4e-8bc6-f1ec9813b45c))
- **Parity:** `0 ULP` / `0.000e0` across all 108 frozen golden files (`f32`/`f64`, LMS/NLMS/RLS, Sample & Block modes), `0` NaN/Inf, positive NLMS denominators, symmetric Cholesky-PSD RLS matrices.
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (byte-identical to Stage 2 `src/dsp.rs`).
- **Pinned baseline (`taskset -c 0`, `long` N=32,768):** `lms_f64` 21.3–44.1 ns/s, `nlms_f64` 51.1–56.2 ns/s, `rls_f64` 154.9–280.1 ns/s (to be re-pinned in idle window during Stage 5 3-way).

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` ([rattle-dsp-flow: adaptif (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A42fb2821-f204-4084-86db-8c5ab7568554) + Lead audit)
- **Proved crates (4 crates, `#![total]`, `proved = True`, 0 axioms):**
  - `prototypes/adaptif/lms_nlms` (`lms_nlms`): proved LMS/NLMS (`f64`/`f32`, Sample & Block) + 6 arbitrary-dim `ℚ` theorems (`norm_sq_nonneg`, `nlms_denom_pos`, `dot_update_identity`, `lms_aposteriori_identity`, `nlms_aposteriori_identity`, `nlms_error_contraction`).
  - `prototypes/adaptif/rls_core` (`rls_core`): proved RLS (`f64`/`f32`, Sample & Block) + 6 arbitrary-dim `ℚ` theorems (`rls_xt_p_eq_px`, `rls_p_update_symmetric_general`, `rls_denom_eq_quad`, `rls_denom_pos`, `rls_init_symmetric`, `rls_init_psd`).
  - `prototypes/adaptif/opt_adaptif` (`opt_adaptif`): proved `f64x4`/`f32x8` optimized LMS, NLMS, and RLS kernels.
  - `prototypes/adaptif` (`adaptif_bridge` + `libadaptif_rattle.so`): `rattle_join(o3 = True, whole_program = True)` + `cc_binary(..., linkopts = ["-fuse-ld=bfd"])`.
- **Integration & Parity:** `ADAPTIF_RATTLE=rust|lms|rls|all|opt` all pass `108/108` golden files at strict **`0 ULP`** (`0` NaN/Inf).

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Planted-bug rejections (3/3 rejected, cleanly restored & re-tested with `--nocache_test_results`):**
  - `lms_nlms`: removed causal guard `if k <= n` -> rejected (`overflow_sub-n`).
  - `rls_core`: off-by-one `r2 * m + col + 1` -> rejected (`in_bounds-p_mat-3`).
  - `opt_adaptif`: prefix split `15` -> `14` -> rejected (`hot-init`).
- **Assembly audit (`objdump -d libadaptif_rattle.so`):** **0 `ud2` traps** across all 12 proved kernels (`933` `ymm` in `opt_rls_adapt_f64`, `605` `ymm` in `opt_rls_adapt_f32`).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Bucket A backport (default pure-Rust `dsp.rs`):** direct reverse-indexed `noise_ref` windowing, hoisted `mu_e`, `M=16` prefix/steady-state split with register-pinned reversed weights & dual-pipe NLMS, contiguous row-major `M=8` RLS with runtime-dispatched AVX2 + scalar fallback.
- **Bucket B (Rattle-only):** 12 `ℚ` formal theorems, `0`-`ud2` bounds/underflow elision without `unsafe`, explicit `core::simd` + whole-program `-O3`.
- **3-Way Pinned Benchmark (`taskset -c 0`, 17 rounds, seed `42`, `N = 32,768`, `dsp_flow/adaptif/bench/{timings.csv,run.json}`):**

| Kernel | `orig` (ns/s) | `rattle-opt` (ns/s \| ×) | `backport` (ns/s \| ×) | Capture |
|---|---:|---:|---:|---:|
| `lms_f64` (`M=16`) | `22.840` | `13.472` (`1.70×`) | `14.237` (`1.60×`) | 91.8% |
| `lms_f32` (`M=16`) | `23.694` | `13.922` (`1.70×`) | `14.025` (`1.69×`) | 98.9% |
| `nlms_f64` (`M=16`) | `29.928` | `13.624` (`2.20×`) | `16.438` (`1.82×`) | 82.7% |
| `nlms_f32` (`M=16`) | `31.374` | `15.529` (`2.02×`) | `18.680` (`1.68×`) | 80.1% |
| `rls_f64` (`M=8`) | `133.630` | `38.875` (`3.44×`) | `43.432` (`3.08×`) | 95.2% |
| `rls_f32` (`M=8`) | `128.170` | `31.774` (`4.03×`) | `28.598` (`4.48×`) | 103.3% |
| `end_to_end_6k` | `61.461` | `21.155` (`2.91×`) | `22.686` (`2.71×`) | 96.2% |

## Stage 6 — Final Check
- **Status:** `done` — `./dsp_flow/adaptif/check` exits `0` (zero axioms, Bazel `3/3` tests, `0` `ud2` verified, `cargo fmt --check`, zero-Rattle `108/108` goldens, Rattle across all 5 `ADAPTIF_RATTLE` modes).
