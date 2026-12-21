//! Opt-in Rattle FFI dispatch (`--features rattle`) controlled by `ADAPTIF_RATTLE`.
//! The default Cargo build omits this module and has zero Bazel/Rattle/cdylib dependency.
//!
//! Rattle C ABI passes every `&[T]` / `&mut [T]` as two separate scalar arguments
//! `(ptr, len)` rather than a 16-byte struct.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSelector {
    Rust,
    Lms,
    Rls,
    All,
    Opt,
}

impl KernelSelector {
    pub fn active() -> Self {
        static SELECTED: OnceLock<KernelSelector> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("ADAPTIF_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("lms") => Self::Lms,
            Ok("rls") => Self::Rls,
            Ok("opt") => Self::Opt,
            other => {
                panic!("ADAPTIF_RATTLE must be rust, lms, rls, all, or opt (got {other:?})")
            }
        })
    }

    pub fn use_lms_nlms(self) -> Option<bool> {
        match self {
            Self::Rust | Self::Rls => None,
            Self::Lms | Self::All => Some(false),
            Self::Opt => Some(true),
        }
    }

    pub fn use_rls(self) -> Option<bool> {
        match self {
            Self::Rust | Self::Lms => None,
            Self::Rls | Self::All => Some(false),
            Self::Opt => Some(true),
        }
    }
}

unsafe extern "C" {
    fn adaptif_lms_adapt_f64(
        step_size: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_lms_adapt_f32(
        step_size: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );

    fn adaptif_nlms_adapt_f64(
        step_size: f64,
        eps: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        last_denom: &mut f64,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_nlms_adapt_f32(
        step_size: f32,
        eps: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        last_denom: &mut f32,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );

    fn adaptif_rls_adapt_f64(
        forgetting_factor: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        p_ptr: *mut f64,
        p_len: usize,
        k_ptr: *mut f64,
        k_len: usize,
        last_denom: &mut f64,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_rls_adapt_f32(
        forgetting_factor: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        p_ptr: *mut f32,
        p_len: usize,
        k_ptr: *mut f32,
        k_len: usize,
        last_denom: &mut f32,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );

    fn adaptif_opt_lms_adapt_f64(
        step_size: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_opt_lms_adapt_f32(
        step_size: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );

    fn adaptif_opt_nlms_adapt_f64(
        step_size: f64,
        eps: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        last_denom: &mut f64,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_opt_nlms_adapt_f32(
        step_size: f32,
        eps: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        last_denom: &mut f32,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );

    fn adaptif_opt_rls_adapt_f64(
        forgetting_factor: f64,
        block_size: usize,
        weights_ptr: *mut f64,
        weights_len: usize,
        p_ptr: *mut f64,
        p_len: usize,
        k_ptr: *mut f64,
        k_len: usize,
        last_denom: &mut f64,
        input_ptr: *const f64,
        input_len: usize,
        noise_ptr: *const f64,
        noise_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn adaptif_opt_rls_adapt_f32(
        forgetting_factor: f32,
        block_size: usize,
        weights_ptr: *mut f32,
        weights_len: usize,
        p_ptr: *mut f32,
        p_len: usize,
        k_ptr: *mut f32,
        k_len: usize,
        last_denom: &mut f32,
        input_ptr: *const f32,
        input_len: usize,
        noise_ptr: *const f32,
        noise_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
    );
}

pub fn lms_adapt_f64(
    step_size: f64,
    block_size: usize,
    weights: &mut [f64],
    input_signal: &[f64],
    noise_ref: &[f64],
    out: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_lms_adapt_f64(
                step_size,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_lms_adapt_f64(
                step_size,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

pub fn lms_adapt_f32(
    step_size: f32,
    block_size: usize,
    weights: &mut [f32],
    input_signal: &[f32],
    noise_ref: &[f32],
    out: &mut [f32],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_lms_adapt_f32(
                step_size,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_lms_adapt_f32(
                step_size,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nlms_adapt_f64(
    step_size: f64,
    eps: f64,
    block_size: usize,
    weights: &mut [f64],
    last_denom: &mut f64,
    input_signal: &[f64],
    noise_ref: &[f64],
    out: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_nlms_adapt_f64(
                step_size,
                eps,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_nlms_adapt_f64(
                step_size,
                eps,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nlms_adapt_f32(
    step_size: f32,
    eps: f32,
    block_size: usize,
    weights: &mut [f32],
    last_denom: &mut f32,
    input_signal: &[f32],
    noise_ref: &[f32],
    out: &mut [f32],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_nlms_adapt_f32(
                step_size,
                eps,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_nlms_adapt_f32(
                step_size,
                eps,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rls_adapt_f64(
    forgetting_factor: f64,
    block_size: usize,
    weights: &mut [f64],
    p_mat: &mut [f64],
    kalman_gain: &mut [f64],
    last_denom: &mut f64,
    input_signal: &[f64],
    noise_ref: &[f64],
    out: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_rls_adapt_f64(
                forgetting_factor,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                p_mat.as_mut_ptr(),
                p_mat.len(),
                kalman_gain.as_mut_ptr(),
                kalman_gain.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_rls_adapt_f64(
                forgetting_factor,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                p_mat.as_mut_ptr(),
                p_mat.len(),
                kalman_gain.as_mut_ptr(),
                kalman_gain.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rls_adapt_f32(
    forgetting_factor: f32,
    block_size: usize,
    weights: &mut [f32],
    p_mat: &mut [f32],
    kalman_gain: &mut [f32],
    last_denom: &mut f32,
    input_signal: &[f32],
    noise_ref: &[f32],
    out: &mut [f32],
    opt: bool,
) {
    unsafe {
        if opt {
            adaptif_opt_rls_adapt_f32(
                forgetting_factor,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                p_mat.as_mut_ptr(),
                p_mat.len(),
                kalman_gain.as_mut_ptr(),
                kalman_gain.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            adaptif_rls_adapt_f32(
                forgetting_factor,
                block_size,
                weights.as_mut_ptr(),
                weights.len(),
                p_mat.as_mut_ptr(),
                p_mat.len(),
                kalman_gain.as_mut_ptr(),
                kalman_gain.len(),
                last_denom,
                input_signal.as_ptr(),
                input_signal.len(),
                noise_ref.as_ptr(),
                noise_ref.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}
