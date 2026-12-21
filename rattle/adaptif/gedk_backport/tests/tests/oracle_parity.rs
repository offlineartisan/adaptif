use std::fs;
use std::path::PathBuf;

use adaptif_gedk::dsp::{
    Error, LmsFilter, LmsOptions, NlmsFilter, NlmsOptions, ProcessingMode, RlsFilter, RlsOptions,
    parse_f32_le, parse_f64_le,
};

struct CaseSpec {
    name: &'static str,
    input_name: &'static str,
    samples: usize,
    block_size: usize,
    lms_step_size: f64,
    nlms_step_size: f64,
    nlms_eps: f64,
    rls_forgetting_factor: f64,
    rls_p_init_scale: f64,
}

const M_LMS: usize = 16;
const M_NLMS: usize = 16;
const M_RLS: usize = 8;

const CASES: [CaseSpec; 6] = [
    CaseSpec {
        name: "sysid",
        input_name: "sysid",
        samples: 4096,
        block_size: 1,
        lms_step_size: 2e-2,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
    CaseSpec {
        name: "sysid_block4",
        input_name: "sysid",
        samples: 4096,
        block_size: 4,
        lms_step_size: 2e-2,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
    CaseSpec {
        name: "silence",
        input_name: "silence",
        samples: 1024,
        block_size: 1,
        lms_step_size: 2e-2,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
    CaseSpec {
        name: "impulse",
        input_name: "impulse",
        samples: 1024,
        block_size: 1,
        lms_step_size: 2e-2,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
    CaseSpec {
        name: "extreme",
        input_name: "extreme",
        samples: 2048,
        block_size: 1,
        lms_step_size: 5e-4,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
    CaseSpec {
        name: "long",
        input_name: "long",
        samples: 32768,
        block_size: 1,
        lms_step_size: 2e-2,
        nlms_step_size: 5e-1,
        nlms_eps: 1e-8,
        rls_forgetting_factor: 9.99e-1,
        rls_p_init_scale: 1e0,
    },
];

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_f64(rel: &str) -> Vec<f64> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    parse_f64_le(&bytes)
}

fn load_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    parse_f32_le(&bytes)
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ia = a.to_bits() as i64;
    let ib = b.to_bits() as i64;
    let oa = if ia < 0 { i64::MIN - ia } else { ia };
    let ob = if ib < 0 { i64::MIN - ib } else { ib };
    oa.wrapping_sub(ob).unsigned_abs()
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ia = a.to_bits() as i32;
    let ib = b.to_bits() as i32;
    let oa = if ia < 0 { i32::MIN - ia } else { ia };
    let ob = if ib < 0 { i32::MIN - ib } else { ib };
    oa.wrapping_sub(ob).unsigned_abs()
}

fn compare_f64(label: &str, actual: &[f64], expected: &[f64]) -> (f64, u64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u64;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] non-finite: {a}");
        let abs = (a - e).abs();
        let ulp = ulp_diff_f64(a, e);
        if abs > max_abs {
            max_abs = abs;
        }
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{i}] mismatch: actual={a:e} (0x{:016x}) expected={e:e} (0x{:016x}) ulp={ulp}",
            a.to_bits(),
            e.to_bits()
        );
    }
    (max_abs, max_ulp)
}

fn compare_f32(label: &str, actual: &[f32], expected: &[f32]) -> (f32, u32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f32;
    let mut max_ulp = 0_u32;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] non-finite: {a}");
        let abs = (a - e).abs();
        let ulp = ulp_diff_f32(a, e);
        if abs > max_abs {
            max_abs = abs;
        }
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{i}] mismatch: actual={a:e} (0x{:08x}) expected={e:e} (0x{:08x}) ulp={ulp}",
            a.to_bits(),
            e.to_bits()
        );
    }
    (max_abs, max_ulp)
}

fn check_cholesky_psd(p: &[f64], m: usize) -> (bool, f64) {
    let mut l = vec![0.0_f64; m * m];
    let mut min_pivot = f64::INFINITY;
    for i in 0..m {
        for j in 0..=i {
            let mut sum = 0.5 * (p[i * m + j] + p[j * m + i]);
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return (false, sum);
                }
                let diag = sum.sqrt();
                if diag < min_pivot {
                    min_pivot = diag;
                }
                l[i * m + j] = diag;
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    (true, min_pivot)
}

fn check_rls_matrix_f64(label: &str, p: &[f64], m: usize) {
    assert_eq!(p.len(), m * m);
    let mut p_norm = 0.0_f64;
    for &v in p {
        assert!(v.is_finite(), "{label}: non-finite P entry");
        p_norm = p_norm.max(v.abs());
    }
    let mut max_asym = 0.0_f64;
    for i in 0..m {
        for j in (i + 1)..m {
            max_asym = max_asym.max((p[i * m + j] - p[j * m + i]).abs());
        }
    }
    let asym_rel = if p_norm > 0.0 { max_asym / p_norm } else { 0.0 };
    let (ok, min_piv) = check_cholesky_psd(p, m);
    assert!(
        ok && min_piv > 0.0,
        "{label}: P not Cholesky PSD (min_piv={min_piv:e})"
    );
    assert!(
        asym_rel < 1e-12,
        "{label}: P asymmetry too large: {asym_rel:e}"
    );
}

fn check_rls_matrix_f32(label: &str, p: &[f32], m: usize) {
    assert_eq!(p.len(), m * m);
    let mut p_f64 = Vec::with_capacity(m * m);
    let mut p_norm = 0.0_f64;
    for &v in p {
        assert!(v.is_finite(), "{label}: non-finite P entry");
        let vf = v as f64;
        p_f64.push(vf);
        p_norm = p_norm.max(vf.abs());
    }
    let mut max_asym = 0.0_f64;
    for i in 0..m {
        for j in (i + 1)..m {
            max_asym = max_asym.max((p_f64[i * m + j] - p_f64[j * m + i]).abs());
        }
    }
    let asym_rel = if p_norm > 0.0 { max_asym / p_norm } else { 0.0 };
    let (ok, min_piv) = check_cholesky_psd(&p_f64, m);
    assert!(
        ok && min_piv > 0.0,
        "{label}: P not Cholesky PSD (min_piv={min_piv:e})"
    );
    assert!(
        asym_rel < 1e-6,
        "{label}: P asymmetry too large: {asym_rel:e}"
    );
}

#[test]
fn all_oracle_cases_exact_parity() {
    let mut files_checked = 0usize;

    for case in &CASES {
        let d64 = load_f64(&format!("inputs/{}_f64_d.bin", case.input_name));
        let x64 = load_f64(&format!("inputs/{}_f64_x.bin", case.input_name));
        let d32 = load_f32(&format!("inputs/{}_f32_d.bin", case.input_name));
        let x32 = load_f32(&format!("inputs/{}_f32_x.bin", case.input_name));
        assert_eq!(d64.len(), case.samples);
        assert_eq!(x64.len(), case.samples);
        assert_eq!(d32.len(), case.samples);
        assert_eq!(x32.len(), case.samples);

        let mode = if case.block_size == 1 {
            ProcessingMode::Sample
        } else {
            ProcessingMode::Block {
                block_size: case.block_size,
            }
        };

        // LMS f64
        let mut lms64 = LmsFilter::new(
            LmsOptions {
                step_size: case.lms_step_size,
                window_size: M_LMS,
            },
            mode,
        )
        .unwrap();
        let err = lms64.adapt(&d64, &x64).unwrap();
        let y: Vec<f64> = d64.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f64(
            &format!("{}_lms_f64_err", case.name),
            &err,
            &load_f64(&format!("golden/{}_lms_f64_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f64(
            &format!("{}_lms_f64_y", case.name),
            &y,
            &load_f64(&format!("golden/{}_lms_f64_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f64(
            &format!("{}_lms_f64_w", case.name),
            lms64.weights(),
            &load_f64(&format!("golden/{}_lms_f64_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} lms  f64: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;

        // LMS f32
        let mut lms32 = LmsFilter::new(
            LmsOptions {
                step_size: case.lms_step_size as f32,
                window_size: M_LMS,
            },
            mode,
        )
        .unwrap();
        let err = lms32.adapt(&d32, &x32).unwrap();
        let y: Vec<f32> = d32.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f32(
            &format!("{}_lms_f32_err", case.name),
            &err,
            &load_f32(&format!("golden/{}_lms_f32_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f32(
            &format!("{}_lms_f32_y", case.name),
            &y,
            &load_f32(&format!("golden/{}_lms_f32_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f32(
            &format!("{}_lms_f32_w", case.name),
            lms32.weights(),
            &load_f32(&format!("golden/{}_lms_f32_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} lms  f32: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;

        // NLMS f64
        let mut nlms64 = NlmsFilter::new(
            NlmsOptions {
                step_size: case.nlms_step_size,
                eps: case.nlms_eps,
                window_size: M_NLMS,
            },
            mode,
        )
        .unwrap();
        let err = nlms64.adapt(&d64, &x64).unwrap();
        assert!(nlms64.last_denom().is_finite() && nlms64.last_denom() > 0.0);
        let y: Vec<f64> = d64.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f64(
            &format!("{}_nlms_f64_err", case.name),
            &err,
            &load_f64(&format!("golden/{}_nlms_f64_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f64(
            &format!("{}_nlms_f64_y", case.name),
            &y,
            &load_f64(&format!("golden/{}_nlms_f64_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f64(
            &format!("{}_nlms_f64_w", case.name),
            nlms64.weights(),
            &load_f64(&format!("golden/{}_nlms_f64_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} nlms f64: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;

        // NLMS f32
        let mut nlms32 = NlmsFilter::new(
            NlmsOptions {
                step_size: case.nlms_step_size as f32,
                eps: case.nlms_eps as f32,
                window_size: M_NLMS,
            },
            mode,
        )
        .unwrap();
        let err = nlms32.adapt(&d32, &x32).unwrap();
        assert!(nlms32.last_denom().is_finite() && nlms32.last_denom() > 0.0);
        let y: Vec<f32> = d32.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f32(
            &format!("{}_nlms_f32_err", case.name),
            &err,
            &load_f32(&format!("golden/{}_nlms_f32_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f32(
            &format!("{}_nlms_f32_y", case.name),
            &y,
            &load_f32(&format!("golden/{}_nlms_f32_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f32(
            &format!("{}_nlms_f32_w", case.name),
            nlms32.weights(),
            &load_f32(&format!("golden/{}_nlms_f32_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} nlms f32: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;

        // RLS f64
        let mut rls64 = RlsFilter::new(
            RlsOptions {
                forgetting_factor: case.rls_forgetting_factor,
                p_init_scale: case.rls_p_init_scale,
                window_size: M_RLS,
            },
            mode,
        )
        .unwrap();
        let err = rls64.adapt(&d64, &x64).unwrap();
        assert!(rls64.last_denom().is_finite() && rls64.last_denom() > 0.0);
        check_rls_matrix_f64(
            &format!("{}_rls_f64_P", case.name),
            rls64.inverse_corr_matrix(),
            M_RLS,
        );
        let y: Vec<f64> = d64.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f64(
            &format!("{}_rls_f64_err", case.name),
            &err,
            &load_f64(&format!("golden/{}_rls_f64_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f64(
            &format!("{}_rls_f64_y", case.name),
            &y,
            &load_f64(&format!("golden/{}_rls_f64_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f64(
            &format!("{}_rls_f64_w", case.name),
            rls64.weights(),
            &load_f64(&format!("golden/{}_rls_f64_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} rls  f64: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;

        // RLS f32
        let mut rls32 = RlsFilter::new(
            RlsOptions {
                forgetting_factor: case.rls_forgetting_factor as f32,
                p_init_scale: case.rls_p_init_scale as f32,
                window_size: M_RLS,
            },
            mode,
        )
        .unwrap();
        let err = rls32.adapt(&d32, &x32).unwrap();
        assert!(rls32.last_denom().is_finite() && rls32.last_denom() > 0.0);
        check_rls_matrix_f32(
            &format!("{}_rls_f32_P", case.name),
            rls32.inverse_corr_matrix(),
            M_RLS,
        );
        let y: Vec<f32> = d32.iter().zip(&err).map(|(d, e)| d - e).collect();
        let (e_abs, e_ulp) = compare_f32(
            &format!("{}_rls_f32_err", case.name),
            &err,
            &load_f32(&format!("golden/{}_rls_f32_err.bin", case.name)),
        );
        let (y_abs, y_ulp) = compare_f32(
            &format!("{}_rls_f32_y", case.name),
            &y,
            &load_f32(&format!("golden/{}_rls_f32_y.bin", case.name)),
        );
        let (w_abs, w_ulp) = compare_f32(
            &format!("{}_rls_f32_w", case.name),
            rls32.weights(),
            &load_f32(&format!("golden/{}_rls_f32_w.bin", case.name)),
        );
        println!(
            "PARITY {:<12} rls  f32: err=(max_abs={e_abs:.3e}, max_ulp={e_ulp}) y=(max_abs={y_abs:.3e}, max_ulp={y_ulp}) w=(max_abs={w_abs:.3e}, max_ulp={w_ulp})",
            case.name
        );
        files_checked += 3;
    }

    assert_eq!(files_checked, 108, "expected all 108 golden files checked");
}

#[test]
fn block_remainder_and_filter_mode() {
    // Verify non-divisible block remainder handling and read-only filter()
    let d = vec![1.0_f64, -0.5, 0.25, 0.75, -1.25];
    let x = vec![0.5_f64, 1.0, -0.5, 0.25, 0.8];
    let mut lms = LmsFilter::new(
        LmsOptions {
            step_size: 0.05,
            window_size: 3,
        },
        ProcessingMode::Block { block_size: 2 },
    )
    .unwrap();
    let err = lms.adapt(&d, &x).unwrap();
    assert_eq!(err.len(), d.len());
    assert!(err.iter().all(|v| v.is_finite()));
    let w_before = lms.weights().to_vec();
    let out_f = lms.filter(&d, &x).unwrap();
    assert_eq!(out_f.len(), d.len());
    assert_eq!(lms.weights(), w_before.as_slice());

    // Parameter validation checks
    assert_eq!(
        LmsFilter::new(
            LmsOptions {
                step_size: 0.0_f64,
                window_size: 4
            },
            ProcessingMode::Sample
        )
        .unwrap_err(),
        Error::NonPositiveStepSize
    );
    assert_eq!(
        NlmsFilter::new(
            NlmsOptions {
                step_size: 0.5_f64,
                eps: 0.0,
                window_size: 4
            },
            ProcessingMode::Sample
        )
        .unwrap_err(),
        Error::NonPositiveEpsilon
    );
    assert_eq!(
        RlsFilter::new(
            RlsOptions {
                forgetting_factor: 1.5_f64,
                p_init_scale: 1.0,
                window_size: 4
            },
            ProcessingMode::Sample
        )
        .unwrap_err(),
        Error::InvalidForgettingFactorRange
    );
    assert_eq!(
        RlsFilter::new(
            RlsOptions {
                forgetting_factor: 0.99_f64,
                p_init_scale: 0.0,
                window_size: 4
            },
            ProcessingMode::Sample
        )
        .unwrap_err(),
        Error::NonPositivePInitScale
    );
    assert_eq!(
        LmsFilter::new(
            LmsOptions {
                step_size: 0.1_f64,
                window_size: 4
            },
            ProcessingMode::Block { block_size: 0 }
        )
        .unwrap_err(),
        Error::BlockSizeZero
    );
}
