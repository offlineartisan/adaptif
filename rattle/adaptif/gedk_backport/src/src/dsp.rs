//! Pure-Rust port of `adaptif` adaptive filters (LMS, NLMS, RLS) for `f32` and `f64`.
//!
//! Preserves exact upstream IEEE-754 evaluation order for `0 ULP` parity across
//! `ProcessingMode::Sample` and `ProcessingMode::Block`.

use std::fmt;
use std::iter::Sum;
use std::num::NonZeroUsize;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, Sub};

/// Floating-point scalar trait implemented for `f32` and `f64`.
pub trait Float:
    Copy
    + Default
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + DivAssign
    + Sum
    + fmt::Debug
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    fn is_finite(self) -> bool;
    fn abs(self) -> Self;
    fn to_f64(self) -> f64;
    #[doc(hidden)]
    fn try_rattle_lms(
        _step_size: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn try_rattle_nlms(
        _step_size: Self,
        _eps: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _last_denom: &mut Self,
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn try_rattle_rls(
        _forgetting_factor: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _p_mat: &mut [Self],
        _kalman_gain: &mut [Self],
        _last_denom: &mut Self,
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    fn adapt_lms_fast(
        _step_size: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn adapt_nlms_fast(
        _step_size: Self,
        _eps: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _last_denom: &mut Self,
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn adapt_rls_fast(
        _forgetting_factor: Self,
        _block_size: usize,
        _weights: &mut [Self],
        _p_mat: &mut [Self],
        _kalman_gain: &mut [Self],
        _last_denom: &mut Self,
        _input_signal: &[Self],
        _noise_ref: &[Self],
        _out: &mut [Self],
    ) -> bool {
        false
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_lms(
        step_size: Self,
        block_size: usize,
        weights: &mut [Self],
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_lms_nlms() {
            crate::rattle::lms_adapt_f32(
                step_size,
                block_size,
                weights,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_nlms(
        step_size: Self,
        eps: Self,
        block_size: usize,
        weights: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_lms_nlms() {
            crate::rattle::nlms_adapt_f32(
                step_size,
                eps,
                block_size,
                weights,
                last_denom,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_rls(
        forgetting_factor: Self,
        block_size: usize,
        weights: &mut [Self],
        p_mat: &mut [Self],
        kalman_gain: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_rls() {
            crate::rattle::rls_adapt_f32(
                forgetting_factor,
                block_size,
                weights,
                p_mat,
                kalman_gain,
                last_denom,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }
    fn adapt_lms_fast(
        step_size: Self,
        block_size: usize,
        weights: &mut [Self],
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::lms_adapt_f32(step_size, block_size, weights, input_signal, noise_ref, out);
        true
    }

    fn adapt_nlms_fast(
        step_size: Self,
        eps: Self,
        block_size: usize,
        weights: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::nlms_adapt_f32(
            step_size,
            eps,
            block_size,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
        true
    }

    fn adapt_rls_fast(
        forgetting_factor: Self,
        block_size: usize,
        weights: &mut [Self],
        p_mat: &mut [Self],
        kalman_gain: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::rls_adapt_f32(
            forgetting_factor,
            block_size,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
        true
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_lms(
        step_size: Self,
        block_size: usize,
        weights: &mut [Self],
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_lms_nlms() {
            crate::rattle::lms_adapt_f64(
                step_size,
                block_size,
                weights,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_nlms(
        step_size: Self,
        eps: Self,
        block_size: usize,
        weights: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_lms_nlms() {
            crate::rattle::nlms_adapt_f64(
                step_size,
                eps,
                block_size,
                weights,
                last_denom,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rattle")]
    fn try_rattle_rls(
        forgetting_factor: Self,
        block_size: usize,
        weights: &mut [Self],
        p_mat: &mut [Self],
        kalman_gain: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        if let Some(opt) = crate::rattle::KernelSelector::active().use_rls() {
            crate::rattle::rls_adapt_f64(
                forgetting_factor,
                block_size,
                weights,
                p_mat,
                kalman_gain,
                last_denom,
                input_signal,
                noise_ref,
                out,
                opt,
            );
            true
        } else {
            false
        }
    }
    fn adapt_lms_fast(
        step_size: Self,
        block_size: usize,
        weights: &mut [Self],
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::lms_adapt_f64(step_size, block_size, weights, input_signal, noise_ref, out);
        true
    }

    fn adapt_nlms_fast(
        step_size: Self,
        eps: Self,
        block_size: usize,
        weights: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::nlms_adapt_f64(
            step_size,
            eps,
            block_size,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
        true
    }

    fn adapt_rls_fast(
        forgetting_factor: Self,
        block_size: usize,
        weights: &mut [Self],
        p_mat: &mut [Self],
        kalman_gain: &mut [Self],
        last_denom: &mut Self,
        input_signal: &[Self],
        noise_ref: &[Self],
        out: &mut [Self],
    ) -> bool {
        backport::rls_adapt_f64(
            forgetting_factor,
            block_size,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
        true
    }
}

/// Errors matching upstream `adaptif::Error`.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub enum Error {
    EmptyInputArr,
    WindowSizeZero,
    BlockSizeZero,
    NoiseRefTooShort {
        input_len: usize,
        noise_len: usize,
    },
    OutputLenMismatch {
        input_len: usize,
        output_len: usize,
    },
    NonPositiveStepSize,
    NonPositiveEpsilon,
    InvalidForgettingFactorRange,
    NonPositivePInitScale,
    WeightsDontMatchWindowSize {
        n_weights: usize,
        window_size: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyInputArr => write!(f, "empty input array."),
            Self::WindowSizeZero => write!(f, "window size must be greater than zero."),
            Self::BlockSizeZero => write!(f, "block size must be greater than zero."),
            Self::NoiseRefTooShort {
                input_len,
                noise_len,
            } => write!(
                f,
                "length of the noise reference ({noise_len}) must be equal to or greater than that of the input signal ({input_len})."
            ),
            Self::OutputLenMismatch {
                input_len,
                output_len,
            } => write!(
                f,
                "output slice length ({output_len}) must equal input length ({input_len})."
            ),
            Self::NonPositiveStepSize => write!(f, "step size must be greater than 0.0"),
            Self::NonPositiveEpsilon => write!(f, "epsilon value must be greater than 0.0"),
            Self::InvalidForgettingFactorRange => {
                write!(f, "forgetting factor (lambda) must be > 0.0 and <= 1.0")
            }
            Self::NonPositivePInitScale => write!(
                f,
                "scalar value (delta) used in initializing the inverse correlation matrix must be greater than 0.0"
            ),
            Self::WeightsDontMatchWindowSize {
                n_weights,
                window_size,
            } => write!(
                f,
                "number of weights ({n_weights}) must match the window size ({window_size})"
            ),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Processing mode specifying how often weights are updated.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum ProcessingMode {
    Sample,
    Block { block_size: usize },
}

impl ProcessingMode {
    pub(crate) fn block_size(self) -> Result<NonZeroUsize> {
        let raw = match self {
            Self::Sample => 1,
            Self::Block { block_size } => block_size,
        };
        NonZeroUsize::new(raw).ok_or(Error::BlockSizeZero)
    }
}

/// Fixed-size reverse-chronological sample ring buffer (index `0` is most recent).
#[derive(Debug, Clone)]
pub struct SampleBuffer<F: Float> {
    data: Vec<F>,
    head: usize,
}

impl<F: Float> SampleBuffer<F> {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            data: vec![F::ZERO; capacity],
            head: 0,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.data.fill(F::ZERO);
        self.head = 0;
    }

    #[inline]
    pub(crate) fn push_front(&mut self, value: F) {
        let cap = self.data.len();
        self.head = if self.head == 0 {
            cap - 1
        } else {
            self.head - 1
        };
        self.data[self.head] = value;
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> F {
        let cap = self.data.len();
        let pos = self.head + index;
        if pos < cap {
            self.data[pos]
        } else {
            self.data[pos - cap]
        }
    }

    #[inline]
    pub(crate) fn iter_window(&self, start_idx: usize, len: usize) -> WindowIter<'_, F> {
        WindowIter {
            buffer: self,
            idx: start_idx,
            remaining: len,
        }
    }
}

pub(crate) struct WindowIter<'a, F: Float> {
    buffer: &'a SampleBuffer<F>,
    idx: usize,
    remaining: usize,
}

impl<F: Float> Iterator for WindowIter<'_, F> {
    type Item = F;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            None
        } else {
            let val = self.buffer.get(self.idx);
            self.idx += 1;
            self.remaining -= 1;
            Some(val)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

/// Trait implemented by adaptive weight-update algorithms.
pub trait Algorithm<F: Float> {
    fn update_step(
        &mut self,
        weights: &mut [F],
        error: F,
        noise_buf: &SampleBuffer<F>,
        start: usize,
    );
    fn window_size(&self) -> usize;
    fn reset(&mut self);
}

/// Least Mean Squares (LMS) algorithm parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LmsOptions<F: Float> {
    pub step_size: F,
    pub window_size: usize,
}

/// Least Mean Squares (LMS) update algorithm.
#[derive(Debug, Clone)]
pub struct Lms<F: Float> {
    step_size: F,
    window_size: usize,
}

impl<F: Float> Lms<F> {
    pub fn new(step_size: F, window_size: usize) -> Result<Self> {
        if window_size == 0 {
            return Err(Error::WindowSizeZero);
        }
        if step_size <= F::ZERO {
            return Err(Error::NonPositiveStepSize);
        }
        Ok(Self {
            step_size,
            window_size,
        })
    }
}

impl<F: Float> Algorithm<F> for Lms<F> {
    #[inline]
    fn update_step(
        &mut self,
        weights: &mut [F],
        error: F,
        noise_buf: &SampleBuffer<F>,
        start: usize,
    ) {
        let iter = noise_buf.iter_window(start, self.window_size);
        for (w, x) in weights.iter_mut().zip(iter) {
            *w += self.step_size * error * x;
        }
    }

    #[inline]
    fn window_size(&self) -> usize {
        self.window_size
    }

    #[inline]
    fn reset(&mut self) {}
}

/// Normalized Least Mean Squares (NLMS) algorithm parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NlmsOptions<F: Float> {
    pub step_size: F,
    pub eps: F,
    pub window_size: usize,
}

/// Normalized Least Mean Squares (NLMS) update algorithm.
#[derive(Debug, Clone)]
pub struct Nlms<F: Float> {
    step_size: F,
    eps: F,
    window_size: usize,
    last_denom: F,
}

impl<F: Float> Nlms<F> {
    pub fn new(step_size: F, eps: F, window_size: usize) -> Result<Self> {
        if window_size == 0 {
            return Err(Error::WindowSizeZero);
        }
        if step_size <= F::ZERO {
            return Err(Error::NonPositiveStepSize);
        }
        if eps <= F::ZERO {
            return Err(Error::NonPositiveEpsilon);
        }
        Ok(Self {
            step_size,
            eps,
            window_size,
            last_denom: eps,
        })
    }
}

impl<F: Float> Algorithm<F> for Nlms<F> {
    #[inline]
    fn update_step(
        &mut self,
        weights: &mut [F],
        error: F,
        noise_buf: &SampleBuffer<F>,
        start: usize,
    ) {
        let norm_squared: F = noise_buf
            .iter_window(start, self.window_size)
            .map(|x| x * x)
            .sum();
        let denom = self.eps + norm_squared;
        self.last_denom = denom;
        let step_size_normalized = self.step_size / denom;

        let iter = noise_buf.iter_window(start, self.window_size);
        for (w, x) in weights.iter_mut().zip(iter) {
            *w += step_size_normalized * error * x;
        }
    }

    #[inline]
    fn window_size(&self) -> usize {
        self.window_size
    }

    #[inline]
    fn reset(&mut self) {
        self.last_denom = self.eps;
    }
}

/// Recursive Least Squares (RLS) algorithm parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RlsOptions<F: Float> {
    pub forgetting_factor: F,
    pub p_init_scale: F,
    pub window_size: usize,
}

/// Recursive Least Squares (RLS) update algorithm.
#[derive(Debug, Clone)]
pub struct Rls<F: Float> {
    forgetting_factor: F,
    p_init_scale: F,
    window_size: usize,
    inverse_corr_matrix: Box<[F]>,
    kalman_gain: Box<[F]>,
    last_denom: F,
}

impl<F: Float> Rls<F> {
    pub fn new(forgetting_factor: F, p_init_scale: F, window_size: usize) -> Result<Self> {
        if window_size == 0 {
            return Err(Error::WindowSizeZero);
        }
        if forgetting_factor <= F::ZERO || forgetting_factor > F::ONE {
            return Err(Error::InvalidForgettingFactorRange);
        }
        if p_init_scale <= F::ZERO {
            return Err(Error::NonPositivePInitScale);
        }
        let mut p = vec![F::ZERO; window_size * window_size].into_boxed_slice();
        for i in 0..window_size {
            p[i * window_size + i] = p_init_scale;
        }
        let kalman_gain = vec![F::ZERO; window_size].into_boxed_slice();
        Ok(Self {
            forgetting_factor,
            p_init_scale,
            window_size,
            inverse_corr_matrix: p,
            kalman_gain,
            last_denom: forgetting_factor,
        })
    }

    #[inline]
    pub fn inverse_corr_matrix(&self) -> &[F] {
        &self.inverse_corr_matrix
    }

    #[inline]
    pub fn last_denom(&self) -> F {
        self.last_denom
    }
}

impl<F: Float> Algorithm<F> for Rls<F> {
    fn update_step(
        &mut self,
        weights: &mut [F],
        error: F,
        noise_buf: &SampleBuffer<F>,
        start: usize,
    ) {
        let m = self.window_size;
        let lambda = self.forgetting_factor;

        // 1. Compute Kalman gain numerator: P(n-1) * x(n)
        for (k_i, row) in self
            .kalman_gain
            .iter_mut()
            .zip(self.inverse_corr_matrix.chunks_exact(m))
        {
            *k_i = row
                .iter()
                .copied()
                .zip(noise_buf.iter_window(start, m))
                .map(|(px, x)| px * x)
                .sum::<F>();
        }

        // 2. Denominator: lambda + x(n)^T * P(n-1) * x(n)
        let denom = lambda
            + noise_buf
                .iter_window(start, m)
                .zip(self.kalman_gain.iter().copied())
                .map(|(x, num)| x * num)
                .sum::<F>();
        self.last_denom = denom;

        // 3. Normalize Kalman gain
        for k_i in self.kalman_gain.iter_mut() {
            *k_i /= denom;
        }

        // 4. Update weights: w(n) = w(n-1) + k(n) * e(n)
        for (w, &k_i) in weights.iter_mut().zip(self.kalman_gain.iter()) {
            *w += k_i * error;
        }

        // 5. In-place column-wise P update matching upstream InverseCorrMatrix::update
        for col in 0..m {
            let p_col = self
                .inverse_corr_matrix
                .iter()
                .copied()
                .skip(col)
                .step_by(m);
            let xt_p_col: F = noise_buf
                .iter_window(start, m)
                .zip(p_col)
                .map(|(x, p_val)| x * p_val)
                .sum::<F>();

            for (row, &k_i) in self.kalman_gain.iter().enumerate() {
                let idx = row * m + col;
                self.inverse_corr_matrix[idx] =
                    (self.inverse_corr_matrix[idx] - k_i * xt_p_col) / lambda;
            }
        }
    }

    #[inline]
    fn window_size(&self) -> usize {
        self.window_size
    }

    fn reset(&mut self) {
        self.inverse_corr_matrix.fill(F::ZERO);
        for i in 0..self.window_size {
            self.inverse_corr_matrix[i * self.window_size + i] = self.p_init_scale;
        }
        self.kalman_gain.fill(F::ZERO);
        self.last_denom = self.forgetting_factor;
    }
}

/// Generic adaptive filter engine matching upstream `adaptif::filters::FilterBase`.
#[derive(Debug, Clone)]
pub struct FilterBase<F: Float, A: Algorithm<F>> {
    algorithm: A,
    weights: Box<[F]>,
    block_size: usize,
    noise_buf: SampleBuffer<F>,
    error_buf: SampleBuffer<F>,
}

impl<F: Float, A: Algorithm<F>> FilterBase<F, A> {
    pub fn new(algorithm: A, block_size: usize) -> Result<Self> {
        let block_size = NonZeroUsize::new(block_size)
            .ok_or(Error::BlockSizeZero)?
            .get();
        let window_size = algorithm.window_size();
        let weights = vec![F::ZERO; window_size].into_boxed_slice();
        let noise_buf = SampleBuffer::new(window_size + block_size - 1);
        let error_buf = SampleBuffer::new(block_size);
        Ok(Self {
            algorithm,
            weights,
            block_size,
            noise_buf,
            error_buf,
        })
    }

    #[inline]
    pub fn window_size(&self) -> usize {
        self.algorithm.window_size()
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn weights(&self) -> &[F] {
        &self.weights
    }

    #[inline]
    pub fn algorithm(&self) -> &A {
        &self.algorithm
    }

    pub fn load_weights(&mut self, weights: Vec<F>) -> Result<()> {
        if weights.len() != self.window_size() {
            return Err(Error::WeightsDontMatchWindowSize {
                n_weights: weights.len(),
                window_size: self.window_size(),
            });
        }
        self.weights.copy_from_slice(&weights);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.weights.fill(F::ZERO);
        self.noise_buf.clear();
        self.error_buf.clear();
        self.algorithm.reset();
    }

    /// Adapts the filter over `input_signal` and `noise_ref`, returning error `e[n] = d[n] - y[n]`.
    pub fn adapt(&mut self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        let mut out = vec![F::ZERO; input_signal.len()];
        self.adapt_into(input_signal, noise_ref, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation variant of [`Self::adapt`] writing `e[n] = d[n] - y[n]` into `out`.
    pub fn adapt_into(&mut self, input_signal: &[F], noise_ref: &[F], out: &mut [F]) -> Result<()> {
        if input_signal.is_empty() {
            return Err(Error::EmptyInputArr);
        }
        if noise_ref.len() < input_signal.len() {
            return Err(Error::NoiseRefTooShort {
                input_len: input_signal.len(),
                noise_len: noise_ref.len(),
            });
        }
        if out.len() != input_signal.len() {
            return Err(Error::OutputLenMismatch {
                input_len: input_signal.len(),
                output_len: out.len(),
            });
        }

        self.noise_buf.clear();
        self.error_buf.clear();

        let n_samples = input_signal.len();
        let block_size = self.block_size;
        let remainder = n_samples % block_size;
        let whole_blocks_end = n_samples - remainder;

        for block_start in (0..whole_blocks_end).step_by(block_size) {
            let block_end = block_start + block_size;
            process_block(
                block_start,
                block_end,
                &self.weights,
                input_signal,
                noise_ref,
                &mut self.noise_buf,
                &mut self.error_buf,
                out,
            );
            for window_start in 0..block_size {
                let window_error = self.error_buf.get(window_start);
                self.algorithm.update_step(
                    &mut self.weights,
                    window_error,
                    &self.noise_buf,
                    window_start,
                );
            }
        }

        if remainder > 0 {
            process_block(
                whole_blocks_end,
                n_samples,
                &self.weights,
                input_signal,
                noise_ref,
                &mut self.noise_buf,
                &mut self.error_buf,
                out,
            );
            for window_start in 0..remainder {
                let window_error = self.error_buf.get(window_start);
                self.algorithm.update_step(
                    &mut self.weights,
                    window_error,
                    &self.noise_buf,
                    window_start,
                );
            }
        }

        Ok(())
    }

    /// Applies the filter without updating weights.
    pub fn filter(&self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        if input_signal.is_empty() {
            return Err(Error::EmptyInputArr);
        }
        if noise_ref.len() < input_signal.len() {
            return Err(Error::NoiseRefTooShort {
                input_len: input_signal.len(),
                noise_len: noise_ref.len(),
            });
        }
        let mut out = vec![F::ZERO; input_signal.len()];
        let mut noise_buf = SampleBuffer::new(self.window_size() + self.block_size - 1);
        let mut error_buf = SampleBuffer::new(self.block_size);
        let n_samples = input_signal.len();
        for block_start in (0..n_samples).step_by(self.block_size) {
            let block_end = (block_start + self.block_size).min(n_samples);
            process_block(
                block_start,
                block_end,
                &self.weights,
                input_signal,
                noise_ref,
                &mut noise_buf,
                &mut error_buf,
                &mut out,
            );
        }
        Ok(out)
    }
}

#[inline]
fn validate_adapt_args<F: Float>(input_signal: &[F], noise_ref: &[F], out: &mut [F]) -> Result<()> {
    if input_signal.is_empty() {
        return Err(Error::EmptyInputArr);
    }
    if noise_ref.len() < input_signal.len() {
        return Err(Error::NoiseRefTooShort {
            input_len: input_signal.len(),
            noise_len: noise_ref.len(),
        });
    }
    if out.len() != input_signal.len() {
        return Err(Error::OutputLenMismatch {
            input_len: input_signal.len(),
            output_len: out.len(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn process_block<F: Float>(
    start: usize,
    end: usize,
    weights: &[F],
    input_signal: &[F],
    noise_ref: &[F],
    noise_buf: &mut SampleBuffer<F>,
    error_buf: &mut SampleBuffer<F>,
    out: &mut [F],
) {
    let m = weights.len();
    for n in start..end {
        noise_buf.push_front(noise_ref[n]);
        let y: F = weights
            .iter()
            .copied()
            .zip(noise_buf.iter_window(0, m))
            .map(|(w, x)| w * x)
            .sum();
        let err = input_signal[n] - y;
        error_buf.push_front(err);
        out[n] = err;
    }
}

/// Least Mean Squares (LMS) adaptive filter.
#[derive(Debug, Clone)]
pub struct LmsFilter<F: Float> {
    inner: FilterBase<F, Lms<F>>,
}

impl<F: Float> LmsFilter<F> {
    pub fn new(options: LmsOptions<F>, mode: ProcessingMode) -> Result<Self> {
        let block_size = mode.block_size()?.get();
        let alg = Lms::new(options.step_size, options.window_size)?;
        Ok(Self {
            inner: FilterBase::new(alg, block_size)?,
        })
    }

    pub fn adapt(&mut self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        let mut out = vec![F::ZERO; input_signal.len()];
        self.adapt_into(input_signal, noise_ref, &mut out)?;
        Ok(out)
    }

    pub fn adapt_into(&mut self, input_signal: &[F], noise_ref: &[F], out: &mut [F]) -> Result<()> {
        validate_adapt_args(input_signal, noise_ref, out)?;
        if F::try_rattle_lms(
            self.inner.algorithm.step_size,
            self.inner.block_size,
            &mut self.inner.weights,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        if F::adapt_lms_fast(
            self.inner.algorithm.step_size,
            self.inner.block_size,
            &mut self.inner.weights,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        self.inner.adapt_into(input_signal, noise_ref, out)
    }

    pub fn filter(&self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        self.inner.filter(input_signal, noise_ref)
    }

    pub fn load_weights(&mut self, weights: Vec<F>) -> Result<()> {
        self.inner.load_weights(weights)
    }

    pub fn weights(&self) -> &[F] {
        self.inner.weights()
    }

    pub fn window_size(&self) -> usize {
        self.inner.window_size()
    }

    pub fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Normalized Least Mean Squares (NLMS) adaptive filter.
#[derive(Debug, Clone)]
pub struct NlmsFilter<F: Float> {
    inner: FilterBase<F, Nlms<F>>,
}

impl<F: Float> NlmsFilter<F> {
    pub fn new(options: NlmsOptions<F>, mode: ProcessingMode) -> Result<Self> {
        let block_size = mode.block_size()?.get();
        let alg = Nlms::new(options.step_size, options.eps, options.window_size)?;
        Ok(Self {
            inner: FilterBase::new(alg, block_size)?,
        })
    }

    pub fn adapt(&mut self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        let mut out = vec![F::ZERO; input_signal.len()];
        self.adapt_into(input_signal, noise_ref, &mut out)?;
        Ok(out)
    }

    pub fn adapt_into(&mut self, input_signal: &[F], noise_ref: &[F], out: &mut [F]) -> Result<()> {
        validate_adapt_args(input_signal, noise_ref, out)?;
        if F::try_rattle_nlms(
            self.inner.algorithm.step_size,
            self.inner.algorithm.eps,
            self.inner.block_size,
            &mut self.inner.weights,
            &mut self.inner.algorithm.last_denom,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        if F::adapt_nlms_fast(
            self.inner.algorithm.step_size,
            self.inner.algorithm.eps,
            self.inner.block_size,
            &mut self.inner.weights,
            &mut self.inner.algorithm.last_denom,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        self.inner.adapt_into(input_signal, noise_ref, out)
    }

    pub fn filter(&self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        self.inner.filter(input_signal, noise_ref)
    }

    pub fn load_weights(&mut self, weights: Vec<F>) -> Result<()> {
        self.inner.load_weights(weights)
    }

    pub fn weights(&self) -> &[F] {
        self.inner.weights()
    }

    pub fn window_size(&self) -> usize {
        self.inner.window_size()
    }

    pub fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn last_denom(&self) -> F {
        self.inner.algorithm().last_denom
    }
}

/// Recursive Least Squares (RLS) adaptive filter.
#[derive(Debug, Clone)]
pub struct RlsFilter<F: Float> {
    inner: FilterBase<F, Rls<F>>,
}

impl<F: Float> RlsFilter<F> {
    pub fn new(options: RlsOptions<F>, mode: ProcessingMode) -> Result<Self> {
        let block_size = mode.block_size()?.get();
        let alg = Rls::new(
            options.forgetting_factor,
            options.p_init_scale,
            options.window_size,
        )?;
        Ok(Self {
            inner: FilterBase::new(alg, block_size)?,
        })
    }

    pub fn adapt(&mut self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        let mut out = vec![F::ZERO; input_signal.len()];
        self.adapt_into(input_signal, noise_ref, &mut out)?;
        Ok(out)
    }

    pub fn adapt_into(&mut self, input_signal: &[F], noise_ref: &[F], out: &mut [F]) -> Result<()> {
        validate_adapt_args(input_signal, noise_ref, out)?;
        if F::try_rattle_rls(
            self.inner.algorithm.forgetting_factor,
            self.inner.block_size,
            &mut self.inner.weights,
            &mut self.inner.algorithm.inverse_corr_matrix,
            &mut self.inner.algorithm.kalman_gain,
            &mut self.inner.algorithm.last_denom,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        if F::adapt_rls_fast(
            self.inner.algorithm.forgetting_factor,
            self.inner.block_size,
            &mut self.inner.weights,
            &mut self.inner.algorithm.inverse_corr_matrix,
            &mut self.inner.algorithm.kalman_gain,
            &mut self.inner.algorithm.last_denom,
            input_signal,
            noise_ref,
            out,
        ) {
            return Ok(());
        }
        self.inner.adapt_into(input_signal, noise_ref, out)
    }

    pub fn filter(&self, input_signal: &[F], noise_ref: &[F]) -> Result<Vec<F>> {
        self.inner.filter(input_signal, noise_ref)
    }

    pub fn load_weights(&mut self, weights: Vec<F>) -> Result<()> {
        self.inner.load_weights(weights)
    }

    pub fn weights(&self) -> &[F] {
        self.inner.weights()
    }

    pub fn window_size(&self) -> usize {
        self.inner.window_size()
    }

    pub fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn inverse_corr_matrix(&self) -> &[F] {
        self.inner.algorithm().inverse_corr_matrix()
    }

    pub fn last_denom(&self) -> F {
        self.inner.algorithm().last_denom()
    }
}

/// Parse raw little-endian IEEE-754 `f64` bytes.
pub fn parse_f64_le(bytes: &[u8]) -> Vec<f64> {
    assert_eq!(
        bytes.len() % 8,
        0,
        "f64 binary length must be multiple of 8"
    );
    bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// Parse raw little-endian IEEE-754 `f32` bytes.
pub fn parse_f32_le(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(
        bytes.len() % 4,
        0,
        "f32 binary length must be multiple of 4"
    );
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// Bucket A pure-Rust backports of the Rattle optimizations (exact `0 ULP` parity,
/// zero Rattle coupling, safe runtime AVX2 feature dispatch with portable scalar fallback).
mod backport {
    #[inline(always)]
    fn tap_f64(noise_ref: &[f64], n: usize, k: usize) -> f64 {
        if k <= n { noise_ref[n - k] } else { 0.0 }
    }

    #[inline(always)]
    fn tap_f32(noise_ref: &[f32], n: usize, k: usize) -> f32 {
        if k <= n { noise_ref[n - k] } else { 0.0 }
    }

    #[inline(always)]
    fn lms_general_f64(
        step_size: f64,
        block_size: usize,
        weights: &mut [f64],
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f64;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f64(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let mu_e = step_size * out[pos];
                for (k, wk) in weights.iter_mut().enumerate().take(m) {
                    *wk += mu_e * tap_f64(noise_ref, pos, k);
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    fn lms_general_f32(
        step_size: f32,
        block_size: usize,
        weights: &mut [f32],
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f32;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f32(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let mu_e = step_size * out[pos];
                for (k, wk) in weights.iter_mut().enumerate().take(m) {
                    *wk += mu_e * tap_f32(noise_ref, pos, k);
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    fn lms16_body_f64(
        step_size: f64,
        weights: &mut [f64; 16],
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut wr0 = [weights[3], weights[2], weights[1], weights[0]];
        let mut wr1 = [weights[7], weights[6], weights[5], weights[4]];
        let mut wr2 = [weights[11], weights[10], weights[9], weights[8]];
        let mut wr3 = [weights[15], weights[14], weights[13], weights[12]];

        let prefix_end = n_samples.min(15);
        for n in 0..prefix_end {
            let xr0 = [
                tap_f64(noise, n, 3),
                tap_f64(noise, n, 2),
                tap_f64(noise, n, 1),
                tap_f64(noise, n, 0),
            ];
            let xr1 = [
                tap_f64(noise, n, 7),
                tap_f64(noise, n, 6),
                tap_f64(noise, n, 5),
                tap_f64(noise, n, 4),
            ];
            let xr2 = [
                tap_f64(noise, n, 11),
                tap_f64(noise, n, 10),
                tap_f64(noise, n, 9),
                tap_f64(noise, n, 8),
            ];
            let xr3 = [
                tap_f64(noise, n, 15),
                tap_f64(noise, n, 14),
                tap_f64(noise, n, 13),
                tap_f64(noise, n, 12),
            ];
            let mut y = 0.0_f64;
            for i in (0..4).rev() {
                y += wr0[i] * xr0[i];
            }
            for i in (0..4).rev() {
                y += wr1[i] * xr1[i];
            }
            for i in (0..4).rev() {
                y += wr2[i] * xr2[i];
            }
            for i in (0..4).rev() {
                y += wr3[i] * xr3[i];
            }
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_size * err;
            for i in 0..4 {
                wr0[i] += mu_e * xr0[i];
                wr1[i] += mu_e * xr1[i];
                wr2[i] += mu_e * xr2[i];
                wr3[i] += mu_e * xr3[i];
            }
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 15..=n];
            let p0 = [
                wr0[0] * win[12],
                wr0[1] * win[13],
                wr0[2] * win[14],
                wr0[3] * win[15],
            ];
            let mut y = (((0.0_f64 + p0[3]) + p0[2]) + p0[1]) + p0[0];
            let p1 = [
                wr1[0] * win[8],
                wr1[1] * win[9],
                wr1[2] * win[10],
                wr1[3] * win[11],
            ];
            y = (((y + p1[3]) + p1[2]) + p1[1]) + p1[0];
            let p2 = [
                wr2[0] * win[4],
                wr2[1] * win[5],
                wr2[2] * win[6],
                wr2[3] * win[7],
            ];
            y = (((y + p2[3]) + p2[2]) + p2[1]) + p2[0];
            let p3 = [
                wr3[0] * win[0],
                wr3[1] * win[1],
                wr3[2] * win[2],
                wr3[3] * win[3],
            ];
            y = (((y + p3[3]) + p3[2]) + p3[1]) + p3[0];
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_size * err;
            for i in 0..4 {
                wr0[i] += mu_e * win[12 + i];
                wr1[i] += mu_e * win[8 + i];
                wr2[i] += mu_e * win[4 + i];
                wr3[i] += mu_e * win[i];
            }
        }

        weights[0] = wr0[3];
        weights[1] = wr0[2];
        weights[2] = wr0[1];
        weights[3] = wr0[0];
        weights[4] = wr1[3];
        weights[5] = wr1[2];
        weights[6] = wr1[1];
        weights[7] = wr1[0];
        weights[8] = wr2[3];
        weights[9] = wr2[2];
        weights[10] = wr2[1];
        weights[11] = wr2[0];
        weights[12] = wr3[3];
        weights[13] = wr3[2];
        weights[14] = wr3[1];
        weights[15] = wr3[0];
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn lms16_avx2_f64(
        step_size: f64,
        weights: &mut [f64; 16],
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        lms16_body_f64(step_size, weights, input_signal, noise_ref, out);
    }

    pub(super) fn lms_adapt_f64(
        step_size: f64,
        block_size: usize,
        weights: &mut [f64],
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        if block_size == 1
            && let Ok(w16) = <&mut [f64; 16]>::try_from(weights.as_mut())
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    lms16_avx2_f64(step_size, w16, input_signal, noise_ref, out);
                }
                return;
            }
            lms16_body_f64(step_size, w16, input_signal, noise_ref, out);
            return;
        }
        lms_general_f64(step_size, block_size, weights, input_signal, noise_ref, out);
    }

    #[inline(always)]
    fn lms16_body_f32(
        step_size: f32,
        weights: &mut [f32; 16],
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut wr0 = [
            weights[7], weights[6], weights[5], weights[4], weights[3], weights[2], weights[1],
            weights[0],
        ];
        let mut wr1 = [
            weights[15],
            weights[14],
            weights[13],
            weights[12],
            weights[11],
            weights[10],
            weights[9],
            weights[8],
        ];

        let prefix_end = n_samples.min(15);
        for n in 0..prefix_end {
            let mut xr0 = [0.0_f32; 8];
            let mut xr1 = [0.0_f32; 8];
            for i in 0..8 {
                xr0[i] = tap_f32(noise, n, 7 - i);
                xr1[i] = tap_f32(noise, n, 15 - i);
            }
            let mut y = 0.0_f32;
            for i in (0..8).rev() {
                y += wr0[i] * xr0[i];
            }
            for i in (0..8).rev() {
                y += wr1[i] * xr1[i];
            }
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_size * err;
            for i in 0..8 {
                wr0[i] += mu_e * xr0[i];
                wr1[i] += mu_e * xr1[i];
            }
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 15..=n];
            let mut p0 = [0.0_f32; 8];
            let mut p1 = [0.0_f32; 8];
            for i in 0..8 {
                p0[i] = wr0[i] * win[8 + i];
                p1[i] = wr1[i] * win[i];
            }
            let mut y = 0.0_f32;
            for i in (0..8).rev() {
                y += p0[i];
            }
            for i in (0..8).rev() {
                y += p1[i];
            }
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_size * err;
            for i in 0..8 {
                wr0[i] += mu_e * win[8 + i];
                wr1[i] += mu_e * win[i];
            }
        }

        for i in 0..8 {
            weights[7 - i] = wr0[i];
            weights[15 - i] = wr1[i];
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn lms16_avx2_f32(
        step_size: f32,
        weights: &mut [f32; 16],
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        lms16_body_f32(step_size, weights, input_signal, noise_ref, out);
    }

    pub(super) fn lms_adapt_f32(
        step_size: f32,
        block_size: usize,
        weights: &mut [f32],
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        if block_size == 1
            && let Ok(w16) = <&mut [f32; 16]>::try_from(weights.as_mut())
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    lms16_avx2_f32(step_size, w16, input_signal, noise_ref, out);
                }
                return;
            }
            lms16_body_f32(step_size, w16, input_signal, noise_ref, out);
            return;
        }
        lms_general_f32(step_size, block_size, weights, input_signal, noise_ref, out);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn nlms_general_f64(
        step_size: f64,
        eps: f64,
        block_size: usize,
        weights: &mut [f64],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f64;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f64(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let mut norm_sq = 0.0_f64;
                for k in 0..m {
                    let xk = tap_f64(noise_ref, pos, k);
                    norm_sq += xk * xk;
                }
                let denom = eps + norm_sq;
                *last_denom = denom;
                let mu_e = (step_size / denom) * out[pos];
                for (k, wk) in weights.iter_mut().enumerate().take(m) {
                    *wk += mu_e * tap_f64(noise_ref, pos, k);
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn nlms_general_f32(
        step_size: f32,
        eps: f32,
        block_size: usize,
        weights: &mut [f32],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f32;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f32(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let mut norm_sq = 0.0_f32;
                for k in 0..m {
                    let xk = tap_f32(noise_ref, pos, k);
                    norm_sq += xk * xk;
                }
                let denom = eps + norm_sq;
                *last_denom = denom;
                let mu_e = (step_size / denom) * out[pos];
                for (k, wk) in weights.iter_mut().enumerate().take(m) {
                    *wk += mu_e * tap_f32(noise_ref, pos, k);
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn nlms16_body_f64(
        step_size: f64,
        eps: f64,
        weights: &mut [f64; 16],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut denom_last = *last_denom;
        let mut wr0 = [weights[3], weights[2], weights[1], weights[0]];
        let mut wr1 = [weights[7], weights[6], weights[5], weights[4]];
        let mut wr2 = [weights[11], weights[10], weights[9], weights[8]];
        let mut wr3 = [weights[15], weights[14], weights[13], weights[12]];

        let prefix_end = n_samples.min(15);
        for n in 0..prefix_end {
            let xr0 = [
                tap_f64(noise, n, 3),
                tap_f64(noise, n, 2),
                tap_f64(noise, n, 1),
                tap_f64(noise, n, 0),
            ];
            let xr1 = [
                tap_f64(noise, n, 7),
                tap_f64(noise, n, 6),
                tap_f64(noise, n, 5),
                tap_f64(noise, n, 4),
            ];
            let xr2 = [
                tap_f64(noise, n, 11),
                tap_f64(noise, n, 10),
                tap_f64(noise, n, 9),
                tap_f64(noise, n, 8),
            ];
            let xr3 = [
                tap_f64(noise, n, 15),
                tap_f64(noise, n, 14),
                tap_f64(noise, n, 13),
                tap_f64(noise, n, 12),
            ];
            let mut y = 0.0_f64;
            let mut nsq = 0.0_f64;
            for i in (0..4).rev() {
                y += wr0[i] * xr0[i];
                nsq += xr0[i] * xr0[i];
            }
            for i in (0..4).rev() {
                y += wr1[i] * xr1[i];
                nsq += xr1[i] * xr1[i];
            }
            for i in (0..4).rev() {
                y += wr2[i] * xr2[i];
                nsq += xr2[i] * xr2[i];
            }
            for i in (0..4).rev() {
                y += wr3[i] * xr3[i];
                nsq += xr3[i] * xr3[i];
            }
            let denom = eps + nsq;
            denom_last = denom;
            let step_norm = step_size / denom;
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_norm * err;
            for i in 0..4 {
                wr0[i] += mu_e * xr0[i];
                wr1[i] += mu_e * xr1[i];
                wr2[i] += mu_e * xr2[i];
                wr3[i] += mu_e * xr3[i];
            }
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 15..=n];
            let p0 = [
                wr0[0] * win[12],
                wr0[1] * win[13],
                wr0[2] * win[14],
                wr0[3] * win[15],
            ];
            let q0 = [
                win[12] * win[12],
                win[13] * win[13],
                win[14] * win[14],
                win[15] * win[15],
            ];
            let mut nsq = (((0.0_f64 + q0[3]) + q0[2]) + q0[1]) + q0[0];
            let mut y = (((0.0_f64 + p0[3]) + p0[2]) + p0[1]) + p0[0];

            let p1 = [
                wr1[0] * win[8],
                wr1[1] * win[9],
                wr1[2] * win[10],
                wr1[3] * win[11],
            ];
            let q1 = [
                win[8] * win[8],
                win[9] * win[9],
                win[10] * win[10],
                win[11] * win[11],
            ];
            nsq = (((nsq + q1[3]) + q1[2]) + q1[1]) + q1[0];
            y = (((y + p1[3]) + p1[2]) + p1[1]) + p1[0];

            let p2 = [
                wr2[0] * win[4],
                wr2[1] * win[5],
                wr2[2] * win[6],
                wr2[3] * win[7],
            ];
            let q2 = [
                win[4] * win[4],
                win[5] * win[5],
                win[6] * win[6],
                win[7] * win[7],
            ];
            nsq = (((nsq + q2[3]) + q2[2]) + q2[1]) + q2[0];
            y = (((y + p2[3]) + p2[2]) + p2[1]) + p2[0];

            let p3 = [
                wr3[0] * win[0],
                wr3[1] * win[1],
                wr3[2] * win[2],
                wr3[3] * win[3],
            ];
            let q3 = [
                win[0] * win[0],
                win[1] * win[1],
                win[2] * win[2],
                win[3] * win[3],
            ];
            nsq = (((nsq + q3[3]) + q3[2]) + q3[1]) + q3[0];
            let denom = eps + nsq;
            let step_norm = step_size / denom;
            y = (((y + p3[3]) + p3[2]) + p3[1]) + p3[0];

            let err = input_signal[n] - y;
            out[n] = err;
            denom_last = denom;
            let mu_e = step_norm * err;
            for i in 0..4 {
                wr0[i] += mu_e * win[12 + i];
                wr1[i] += mu_e * win[8 + i];
                wr2[i] += mu_e * win[4 + i];
                wr3[i] += mu_e * win[i];
            }
        }

        *last_denom = denom_last;
        weights[0] = wr0[3];
        weights[1] = wr0[2];
        weights[2] = wr0[1];
        weights[3] = wr0[0];
        weights[4] = wr1[3];
        weights[5] = wr1[2];
        weights[6] = wr1[1];
        weights[7] = wr1[0];
        weights[8] = wr2[3];
        weights[9] = wr2[2];
        weights[10] = wr2[1];
        weights[11] = wr2[0];
        weights[12] = wr3[3];
        weights[13] = wr3[2];
        weights[14] = wr3[1];
        weights[15] = wr3[0];
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn nlms16_avx2_f64(
        step_size: f64,
        eps: f64,
        weights: &mut [f64; 16],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        nlms16_body_f64(
            step_size,
            eps,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nlms_adapt_f64(
        step_size: f64,
        eps: f64,
        block_size: usize,
        weights: &mut [f64],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        if block_size == 1
            && let Ok(w16) = <&mut [f64; 16]>::try_from(weights.as_mut())
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    nlms16_avx2_f64(
                        step_size,
                        eps,
                        w16,
                        last_denom,
                        input_signal,
                        noise_ref,
                        out,
                    );
                }
                return;
            }
            nlms16_body_f64(
                step_size,
                eps,
                w16,
                last_denom,
                input_signal,
                noise_ref,
                out,
            );
            return;
        }
        nlms_general_f64(
            step_size,
            eps,
            block_size,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn nlms16_body_f32(
        step_size: f32,
        eps: f32,
        weights: &mut [f32; 16],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut denom_last = *last_denom;
        let mut wr0 = [
            weights[7], weights[6], weights[5], weights[4], weights[3], weights[2], weights[1],
            weights[0],
        ];
        let mut wr1 = [
            weights[15],
            weights[14],
            weights[13],
            weights[12],
            weights[11],
            weights[10],
            weights[9],
            weights[8],
        ];

        let prefix_end = n_samples.min(15);
        for n in 0..prefix_end {
            let mut xr0 = [0.0_f32; 8];
            let mut xr1 = [0.0_f32; 8];
            for i in 0..8 {
                xr0[i] = tap_f32(noise, n, 7 - i);
                xr1[i] = tap_f32(noise, n, 15 - i);
            }
            let mut y = 0.0_f32;
            let mut nsq = 0.0_f32;
            for i in (0..8).rev() {
                y += wr0[i] * xr0[i];
                nsq += xr0[i] * xr0[i];
            }
            for i in (0..8).rev() {
                y += wr1[i] * xr1[i];
                nsq += xr1[i] * xr1[i];
            }
            let denom = eps + nsq;
            denom_last = denom;
            let step_norm = step_size / denom;
            let err = input_signal[n] - y;
            out[n] = err;
            let mu_e = step_norm * err;
            for i in 0..8 {
                wr0[i] += mu_e * xr0[i];
                wr1[i] += mu_e * xr1[i];
            }
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 15..=n];
            let mut p0 = [0.0_f32; 8];
            let mut q0 = [0.0_f32; 8];
            let mut p1 = [0.0_f32; 8];
            let mut q1 = [0.0_f32; 8];
            for i in 0..8 {
                let x0 = win[8 + i];
                let x1 = win[i];
                p0[i] = wr0[i] * x0;
                q0[i] = x0 * x0;
                p1[i] = wr1[i] * x1;
                q1[i] = x1 * x1;
            }
            let mut nsq = 0.0_f32;
            let mut y = 0.0_f32;
            for i in (0..8).rev() {
                nsq += q0[i];
            }
            for i in (0..8).rev() {
                y += p0[i];
            }
            for i in (0..8).rev() {
                nsq += q1[i];
            }
            let denom = eps + nsq;
            let step_norm = step_size / denom;
            for i in (0..8).rev() {
                y += p1[i];
            }
            let err = input_signal[n] - y;
            out[n] = err;
            denom_last = denom;
            let mu_e = step_norm * err;
            for i in 0..8 {
                wr0[i] += mu_e * win[8 + i];
                wr1[i] += mu_e * win[i];
            }
        }

        *last_denom = denom_last;
        for i in 0..8 {
            weights[7 - i] = wr0[i];
            weights[15 - i] = wr1[i];
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn nlms16_avx2_f32(
        step_size: f32,
        eps: f32,
        weights: &mut [f32; 16],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        nlms16_body_f32(
            step_size,
            eps,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nlms_adapt_f32(
        step_size: f32,
        eps: f32,
        block_size: usize,
        weights: &mut [f32],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        if block_size == 1
            && let Ok(w16) = <&mut [f32; 16]>::try_from(weights.as_mut())
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    nlms16_avx2_f32(
                        step_size,
                        eps,
                        w16,
                        last_denom,
                        input_signal,
                        noise_ref,
                        out,
                    );
                }
                return;
            }
            nlms16_body_f32(
                step_size,
                eps,
                w16,
                last_denom,
                input_signal,
                noise_ref,
                out,
            );
            return;
        }
        nlms_general_f32(
            step_size,
            eps,
            block_size,
            weights,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rls_general_f64(
        forgetting_factor: f64,
        block_size: usize,
        weights: &mut [f64],
        p_mat: &mut [f64],
        kalman_gain: &mut [f64],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut xtp = vec![0.0_f64; m];
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f64;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f64(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let err = out[pos];
                xtp.fill(0.0);
                for r in 0..m {
                    let row = &p_mat[r * m..(r + 1) * m];
                    let xr = tap_f64(noise_ref, pos, r);
                    let mut acc = 0.0_f64;
                    for c in 0..m {
                        acc += row[c] * tap_f64(noise_ref, pos, c);
                        xtp[c] += xr * row[c];
                    }
                    kalman_gain[r] = acc;
                }
                let mut xpx = 0.0_f64;
                for (i, &ki) in kalman_gain.iter().enumerate().take(m) {
                    xpx += tap_f64(noise_ref, pos, i) * ki;
                }
                let denom = forgetting_factor + xpx;
                *last_denom = denom;
                for i in 0..m {
                    let ki = kalman_gain[i] / denom;
                    kalman_gain[i] = ki;
                    weights[i] += ki * err;
                }
                for (r, &kr) in kalman_gain.iter().enumerate().take(m) {
                    let row = &mut p_mat[r * m..(r + 1) * m];
                    for c in 0..m {
                        row[c] = (row[c] - kr * xtp[c]) / forgetting_factor;
                    }
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rls_general_f32(
        forgetting_factor: f32,
        block_size: usize,
        weights: &mut [f32],
        p_mat: &mut [f32],
        kalman_gain: &mut [f32],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let m = weights.len();
        let n_samples = input_signal.len();
        let mut xtp = vec![0.0_f32; m];
        let mut block_start = 0;
        while block_start < n_samples {
            let blen = (n_samples - block_start).min(block_size);
            let block_end = block_start + blen;
            for n in block_start..block_end {
                let mut y = 0.0_f32;
                for (k, &wk) in weights.iter().enumerate() {
                    y += wk * tap_f32(noise_ref, n, k);
                }
                out[n] = input_signal[n] - y;
            }
            for ws in 0..blen {
                let pos = (block_end - 1) - ws;
                let err = out[pos];
                xtp.fill(0.0);
                for r in 0..m {
                    let row = &p_mat[r * m..(r + 1) * m];
                    let xr = tap_f32(noise_ref, pos, r);
                    let mut acc = 0.0_f32;
                    for c in 0..m {
                        acc += row[c] * tap_f32(noise_ref, pos, c);
                        xtp[c] += xr * row[c];
                    }
                    kalman_gain[r] = acc;
                }
                let mut xpx = 0.0_f32;
                for (i, &ki) in kalman_gain.iter().enumerate().take(m) {
                    xpx += tap_f32(noise_ref, pos, i) * ki;
                }
                let denom = forgetting_factor + xpx;
                *last_denom = denom;
                for i in 0..m {
                    let ki = kalman_gain[i] / denom;
                    kalman_gain[i] = ki;
                    weights[i] += ki * err;
                }
                for (r, &kr) in kalman_gain.iter().enumerate().take(m) {
                    let row = &mut p_mat[r * m..(r + 1) * m];
                    for c in 0..m {
                        row[c] = (row[c] - kr * xtp[c]) / forgetting_factor;
                    }
                }
            }
            block_start = block_end;
        }
    }

    #[inline(always)]
    fn rls8_step_f64(
        lam: f64,
        x: [f64; 8],
        d_n: f64,
        w: &mut [f64; 8],
        p: &mut [[f64; 8]; 8],
        k_out: &mut [f64; 8],
        denom_last: &mut f64,
    ) -> f64 {
        let mut y = 0.0_f64;
        for i in 0..8 {
            y += w[i] * x[i];
        }
        let err = d_n - y;

        let mut xtp = [0.0_f64; 8];
        let mut k_num = [0.0_f64; 8];
        for r in 0..8 {
            let row = p[r];
            let xr = x[r];
            let mut acc = 0.0_f64;
            for c in 0..8 {
                acc += row[c] * x[c];
                xtp[c] += xr * row[c];
            }
            k_num[r] = acc;
        }

        let mut xpx = 0.0_f64;
        for i in 0..8 {
            xpx += x[i] * k_num[i];
        }
        let denom = lam + xpx;
        *denom_last = denom;

        let mut k = [0.0_f64; 8];
        for i in 0..8 {
            k[i] = k_num[i] / denom;
            w[i] += k[i] * err;
        }
        *k_out = k;

        for r in 0..8 {
            let kr = k[r];
            for c in 0..8 {
                p[r][c] = (p[r][c] - kr * xtp[c]) / lam;
            }
        }
        err
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rls8_body_f64(
        lam: f64,
        weights: &mut [f64; 8],
        p_mat: &mut [f64; 64],
        kalman_gain: &mut [f64; 8],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut w = *weights;
        let mut k = *kalman_gain;
        let mut denom_last = *last_denom;
        let mut p = [[0.0_f64; 8]; 8];
        for r in 0..8 {
            p[r].copy_from_slice(&p_mat[r * 8..(r + 1) * 8]);
        }

        let prefix_end = n_samples.min(7);
        for n in 0..prefix_end {
            let x = [
                tap_f64(noise, n, 0),
                tap_f64(noise, n, 1),
                tap_f64(noise, n, 2),
                tap_f64(noise, n, 3),
                tap_f64(noise, n, 4),
                tap_f64(noise, n, 5),
                tap_f64(noise, n, 6),
                tap_f64(noise, n, 7),
            ];
            out[n] = rls8_step_f64(
                lam,
                x,
                input_signal[n],
                &mut w,
                &mut p,
                &mut k,
                &mut denom_last,
            );
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 7..=n];
            let x = [
                win[7], win[6], win[5], win[4], win[3], win[2], win[1], win[0],
            ];
            out[n] = rls8_step_f64(
                lam,
                x,
                input_signal[n],
                &mut w,
                &mut p,
                &mut k,
                &mut denom_last,
            );
        }

        *weights = w;
        *kalman_gain = k;
        *last_denom = denom_last;
        for r in 0..8 {
            p_mat[r * 8..(r + 1) * 8].copy_from_slice(&p[r]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rls8_avx2_f64(
        lam: f64,
        weights: &mut [f64; 8],
        p_mat: &mut [f64; 64],
        kalman_gain: &mut [f64; 8],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        rls8_body_f64(
            lam,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rls_adapt_f64(
        forgetting_factor: f64,
        block_size: usize,
        weights: &mut [f64],
        p_mat: &mut [f64],
        kalman_gain: &mut [f64],
        last_denom: &mut f64,
        input_signal: &[f64],
        noise_ref: &[f64],
        out: &mut [f64],
    ) {
        if block_size == 1 && weights.len() == 8 && p_mat.len() == 64 && kalman_gain.len() == 8 {
            let w8 = <&mut [f64; 8]>::try_from(weights).unwrap();
            let p64 = <&mut [f64; 64]>::try_from(p_mat).unwrap();
            let k8 = <&mut [f64; 8]>::try_from(kalman_gain).unwrap();
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    rls8_avx2_f64(
                        forgetting_factor,
                        w8,
                        p64,
                        k8,
                        last_denom,
                        input_signal,
                        noise_ref,
                        out,
                    );
                }
                return;
            }
            rls8_body_f64(
                forgetting_factor,
                w8,
                p64,
                k8,
                last_denom,
                input_signal,
                noise_ref,
                out,
            );
            return;
        }
        rls_general_f64(
            forgetting_factor,
            block_size,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[inline(always)]
    fn rls8_step_f32(
        lam: f32,
        x: [f32; 8],
        d_n: f32,
        w: &mut [f32; 8],
        p: &mut [[f32; 8]; 8],
        k_out: &mut [f32; 8],
        denom_last: &mut f32,
    ) -> f32 {
        let mut y = 0.0_f32;
        for i in 0..8 {
            y += w[i] * x[i];
        }
        let err = d_n - y;

        let mut xtp = [0.0_f32; 8];
        let mut k_num = [0.0_f32; 8];
        for r in 0..8 {
            let row = p[r];
            let xr = x[r];
            let mut acc = 0.0_f32;
            for c in 0..8 {
                acc += row[c] * x[c];
                xtp[c] += xr * row[c];
            }
            k_num[r] = acc;
        }

        let mut xpx = 0.0_f32;
        for i in 0..8 {
            xpx += x[i] * k_num[i];
        }
        let denom = lam + xpx;
        *denom_last = denom;

        let mut k = [0.0_f32; 8];
        for i in 0..8 {
            k[i] = k_num[i] / denom;
            w[i] += k[i] * err;
        }
        *k_out = k;

        for r in 0..8 {
            let kr = k[r];
            for c in 0..8 {
                p[r][c] = (p[r][c] - kr * xtp[c]) / lam;
            }
        }
        err
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rls8_body_f32(
        lam: f32,
        weights: &mut [f32; 8],
        p_mat: &mut [f32; 64],
        kalman_gain: &mut [f32; 8],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        let n_samples = input_signal.len();
        let noise = &noise_ref[..n_samples];
        let mut w = *weights;
        let mut k = *kalman_gain;
        let mut denom_last = *last_denom;
        let mut p = [[0.0_f32; 8]; 8];
        for r in 0..8 {
            p[r].copy_from_slice(&p_mat[r * 8..(r + 1) * 8]);
        }

        let prefix_end = n_samples.min(7);
        for n in 0..prefix_end {
            let x = [
                tap_f32(noise, n, 0),
                tap_f32(noise, n, 1),
                tap_f32(noise, n, 2),
                tap_f32(noise, n, 3),
                tap_f32(noise, n, 4),
                tap_f32(noise, n, 5),
                tap_f32(noise, n, 6),
                tap_f32(noise, n, 7),
            ];
            out[n] = rls8_step_f32(
                lam,
                x,
                input_signal[n],
                &mut w,
                &mut p,
                &mut k,
                &mut denom_last,
            );
        }

        for n in prefix_end..n_samples {
            let win = &noise[n - 7..=n];
            let x = [
                win[7], win[6], win[5], win[4], win[3], win[2], win[1], win[0],
            ];
            out[n] = rls8_step_f32(
                lam,
                x,
                input_signal[n],
                &mut w,
                &mut p,
                &mut k,
                &mut denom_last,
            );
        }

        *weights = w;
        *kalman_gain = k;
        *last_denom = denom_last;
        for r in 0..8 {
            p_mat[r * 8..(r + 1) * 8].copy_from_slice(&p[r]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rls8_avx2_f32(
        lam: f32,
        weights: &mut [f32; 8],
        p_mat: &mut [f32; 64],
        kalman_gain: &mut [f32; 8],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        rls8_body_f32(
            lam,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rls_adapt_f32(
        forgetting_factor: f32,
        block_size: usize,
        weights: &mut [f32],
        p_mat: &mut [f32],
        kalman_gain: &mut [f32],
        last_denom: &mut f32,
        input_signal: &[f32],
        noise_ref: &[f32],
        out: &mut [f32],
    ) {
        if block_size == 1 && weights.len() == 8 && p_mat.len() == 64 && kalman_gain.len() == 8 {
            let w8 = <&mut [f32; 8]>::try_from(weights).unwrap();
            let p64 = <&mut [f32; 64]>::try_from(p_mat).unwrap();
            let k8 = <&mut [f32; 8]>::try_from(kalman_gain).unwrap();
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    rls8_avx2_f32(
                        forgetting_factor,
                        w8,
                        p64,
                        k8,
                        last_denom,
                        input_signal,
                        noise_ref,
                        out,
                    );
                }
                return;
            }
            rls8_body_f32(
                forgetting_factor,
                w8,
                p64,
                k8,
                last_denom,
                input_signal,
                noise_ref,
                out,
            );
            return;
        }
        rls_general_f32(
            forgetting_factor,
            block_size,
            weights,
            p_mat,
            kalman_gain,
            last_denom,
            input_signal,
            noise_ref,
            out,
        );
    }
}
