use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use adaptif_gedk::dsp::{
    LmsFilter, LmsOptions, NlmsFilter, NlmsOptions, ProcessingMode, RlsFilter, RlsOptions,
    parse_f32_le, parse_f64_le,
};

const WARMUP_ITERS: usize = 10;
const BENCH_ROUNDS: usize = 101;

const M_LMS: usize = 16;
const M_NLMS: usize = 16;
const M_RLS: usize = 8;

const LMS_STEP: f64 = 0.02;
const NLMS_STEP: f64 = 0.5;
const NLMS_EPS: f64 = 1e-8;
const RLS_LAMBDA: f64 = 0.999;
const RLS_DELTA: f64 = 1.0;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_f64(rel: &str) -> Vec<f64> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("failed to read f64 oracle input");
    parse_f64_le(&bytes)
}

fn load_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("failed to read f32 oracle input");
    parse_f32_le(&bytes)
}

struct Stats {
    median_ns_per_sample: f64,
    p99_ns_per_sample: f64,
    min_ns_per_sample: f64,
    median_total_us: f64,
}

fn bench_kernel<F>(name: &str, samples: usize, mut run_once: F) -> Stats
where
    F: FnMut() -> f64,
{
    for _ in 0..WARMUP_ITERS {
        let checksum = black_box(run_once());
        assert!(checksum.is_finite(), "{name} produced non-finite output");
    }

    let mut round_ns = Vec::with_capacity(BENCH_ROUNDS);
    for _ in 0..BENCH_ROUNDS {
        let start = Instant::now();
        let checksum = black_box(run_once());
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        assert!(checksum.is_finite(), "{name} produced non-finite output");
        round_ns.push(elapsed_ns);
    }

    round_ns.sort_by(|a, b| a.total_cmp(b));
    let median_ns = round_ns[BENCH_ROUNDS / 2];
    let p99_idx = ((BENCH_ROUNDS - 1) * 99) / 100;
    let p99_ns = round_ns[p99_idx];
    let min_ns = round_ns[0];

    let stats = Stats {
        median_ns_per_sample: median_ns / samples as f64,
        p99_ns_per_sample: p99_ns / samples as f64,
        min_ns_per_sample: min_ns / samples as f64,
        median_total_us: median_ns / 1000.0,
    };

    println!(
        "{name:<14} samples={samples:<6} median={:>7.3} ns/sample  p99={:>7.3} ns/sample  min={:>7.3} ns/sample  (median={:>9.3} us)",
        stats.median_ns_per_sample,
        stats.p99_ns_per_sample,
        stats.min_ns_per_sample,
        stats.median_total_us
    );
    stats
}

fn main() {
    let d_f64 = load_f64("inputs/long_f64_d.bin");
    let x_f64 = load_f64("inputs/long_f64_x.bin");
    let d_f32 = load_f32("inputs/long_f32_d.bin");
    let x_f32 = load_f32("inputs/long_f32_x.bin");

    let n = d_f64.len();
    assert_eq!(n, x_f64.len());
    assert_eq!(n, d_f32.len());
    assert_eq!(n, x_f32.len());

    let mut out_f64 = vec![0.0_f64; n];
    let mut out_f32 = vec![0.0_f32; n];

    let mut lms64 = LmsFilter::new(
        LmsOptions {
            step_size: LMS_STEP,
            window_size: M_LMS,
        },
        ProcessingMode::Sample,
    )
    .expect("LmsFilter f64");
    let mut lms32 = LmsFilter::new(
        LmsOptions {
            step_size: LMS_STEP as f32,
            window_size: M_LMS,
        },
        ProcessingMode::Sample,
    )
    .expect("LmsFilter f32");

    let mut nlms64 = NlmsFilter::new(
        NlmsOptions {
            step_size: NLMS_STEP,
            eps: NLMS_EPS,
            window_size: M_NLMS,
        },
        ProcessingMode::Sample,
    )
    .expect("NlmsFilter f64");
    let mut nlms32 = NlmsFilter::new(
        NlmsOptions {
            step_size: NLMS_STEP as f32,
            eps: NLMS_EPS as f32,
            window_size: M_NLMS,
        },
        ProcessingMode::Sample,
    )
    .expect("NlmsFilter f32");

    let mut rls64 = RlsFilter::new(
        RlsOptions {
            forgetting_factor: RLS_LAMBDA,
            p_init_scale: RLS_DELTA,
            window_size: M_RLS,
        },
        ProcessingMode::Sample,
    )
    .expect("RlsFilter f64");
    let mut rls32 = RlsFilter::new(
        RlsOptions {
            forgetting_factor: RLS_LAMBDA as f32,
            p_init_scale: RLS_DELTA as f32,
            window_size: M_RLS,
        },
        ProcessingMode::Sample,
    )
    .expect("RlsFilter f32");

    println!(
        "adaptif_gedk baseline benchmark (case=long, N={n}, warmup={WARMUP_ITERS}, rounds={BENCH_ROUNDS}, backend=rust)"
    );

    let s1 = bench_kernel("lms_f64", n, || {
        lms64.reset();
        lms64
            .adapt_into(
                black_box(&d_f64),
                black_box(&x_f64),
                black_box(&mut out_f64),
            )
            .expect("lms64 adapt_into");
        out_f64[n - 1]
    });

    let s2 = bench_kernel("lms_f32", n, || {
        lms32.reset();
        lms32
            .adapt_into(
                black_box(&d_f32),
                black_box(&x_f32),
                black_box(&mut out_f32),
            )
            .expect("lms32 adapt_into");
        out_f32[n - 1] as f64
    });

    let s3 = bench_kernel("nlms_f64", n, || {
        nlms64.reset();
        nlms64
            .adapt_into(
                black_box(&d_f64),
                black_box(&x_f64),
                black_box(&mut out_f64),
            )
            .expect("nlms64 adapt_into");
        out_f64[n - 1]
    });

    let s4 = bench_kernel("nlms_f32", n, || {
        nlms32.reset();
        nlms32
            .adapt_into(
                black_box(&d_f32),
                black_box(&x_f32),
                black_box(&mut out_f32),
            )
            .expect("nlms32 adapt_into");
        out_f32[n - 1] as f64
    });

    let s5 = bench_kernel("rls_f64", n, || {
        rls64.reset();
        rls64
            .adapt_into(
                black_box(&d_f64),
                black_box(&x_f64),
                black_box(&mut out_f64),
            )
            .expect("rls64 adapt_into");
        out_f64[n - 1]
    });

    let s6 = bench_kernel("rls_f32", n, || {
        rls32.reset();
        rls32
            .adapt_into(
                black_box(&d_f32),
                black_box(&x_f32),
                black_box(&mut out_f32),
            )
            .expect("rls32 adapt_into");
        out_f32[n - 1] as f64
    });

    let total_median_us = s1.median_total_us
        + s2.median_total_us
        + s3.median_total_us
        + s4.median_total_us
        + s5.median_total_us
        + s6.median_total_us;
    println!("end_to_end_sum_median_us={total_median_us:.3}");
}
