//! Resampling a [`Network`] onto other frequencies, and the axis two networks
//! share.
//!
//! [`Network::cascade`], [`Network::series`], [`Network::parallel`] and
//! [`Network::connect`] need two networks sampled at exactly the same
//! frequencies. Files from different tools or instruments rarely are.
//! [`Network::resample`] evaluates a network at requested frequencies, and
//! [`Network::common_axis`] builds the axis that carries every sample of two
//! networks within the range both cover, so that both can be resampled onto it:
//!
//! ```
//! use sparam::network::resample::Interpolation;
//! use sparam::network::{ComplexMatrix, Network};
//!
//! let matrices = vec![ComplexMatrix::zeros(2, 2); 3];
//! let measured = Network::new(vec![1.0e9, 1.5e9, 2.0e9], vec![50.0; 2], matrices.clone()).unwrap();
//! let simulated = Network::new(vec![1.1e9, 1.6e9, 2.1e9], vec![50.0; 2], matrices).unwrap();
//!
//! let axis = measured.common_axis(&simulated).unwrap();
//! assert_eq!(axis.frequencies, [1.1e9, 1.5e9, 1.6e9, 2.0e9]);
//! let (measured, simulated) = (
//!     measured.resample(&axis.frequencies, Interpolation::Linear).unwrap(),
//!     simulated.resample(&axis.frequencies, Interpolation::Linear).unwrap(),
//! );
//! let cascaded = measured.cascade(&simulated).unwrap();
//! assert_eq!(cascaded.frequencies(), axis.frequencies.as_slice());
//! ```
//!
//! # Method
//!
//! [`Interpolation::Linear`] is the only method. Between two neighbouring
//! samples `f₀ < f < f₁`, every entry of the result is
//! `(1 − t)·S(f₀) + t·S(f₁)` with `t = (f − f₀)/(f₁ − f₀)`. That is linear
//! interpolation of the real and of the imaginary part. Ports and reference
//! impedances are unchanged. It is evaluated as
//! `((f₁ − f)·S(f₀) + (f − f₀)·S(f₁))/(f₁ − f₀)` with the rounding errors of
//! the distances and products carried into the sum, so that the result keeps
//! its relative accuracy when the two terms nearly cancel or `f` is next to a
//! sample. A part that both samples share is returned unchanged.
//!
//! * A requested frequency that equals a stored one returns the stored matrix
//!   exactly, the first and the last included; nothing is recomputed.
//! * The request may be in any order and may repeat a frequency. The result
//!   takes the request as its axis, one matrix per entry.
//! * Linear blending follows the chord between two samples of a curved
//!   response. For an ideal delay line, `S21 = exp(−j·2π·f·τ)`, the error at
//!   a midpoint between samples spaced `Δf` apart is `1 − cos(π·τ·Δf)`, about
//!   `(π·τ·Δf)²/2` while `τ·Δf` is small: a tenth of a turn of phase between
//!   samples costs about 5% at the midpoint, a hundredth of a turn about
//!   0.05%.
//!
//! # Errors
//!
//! Nothing is extrapolated. A requested frequency outside the sampled range
//! is [`NetworkError::FrequencyRange`], naming the first such request. The
//! source axis must be strictly increasing, which [`Network::new`] does not
//! require of a hand-built network; otherwise [`NetworkError::FrequencyOrder`]
//! names the first sample that is not above the one before it. A requested
//! frequency that is negative or not finite is [`NetworkError::FrequencyValue`]
//! and an empty request is [`NetworkError::NoSamples`]. A result outside the
//! finite `f64` range is [`NetworkError::NonFiniteResult`]. No path panics or
//! returns non-finite data.
//!
//! # Passivity
//!
//! Linear interpolation with unchanged references is a convex combination of
//! the two neighbouring matrices. The largest singular value at a requested
//! frequency therefore does not exceed the larger of its two neighbours', up to
//! rounding: samples with `σ_max(S) ≤ 1` stay passive, and a marginally
//! passive network stays within rounding of the bound. This holds for this
//! method only. Splines that overshoot, or interpolating the magnitude and the
//! phase of each entry of a multiport separately, can produce a non-passive
//! matrix from passive samples; neither is offered here.
//!
//! [`verify_passivity`](crate::passivity::verify_passivity) judges a fitted
//! [`RationalAdmittance`](crate::vecfit::RationalAdmittance) model, not
//! sampled data, so it does not apply to a resampled network. The crate has no
//! passivity check of sampled networks.
//!
//! # Common axis
//!
//! [`Network::common_axis`] returns the range both networks cover, from the
//! higher of the two lowest frequencies to the lower of the two highest, and
//! every sample of both within that range in increasing order. Numerically
//! equal frequencies merge, including `-0.0` and `0.0`. Distinct frequencies
//! both remain, even when they differ by a single floating-point step. The
//! port counts may differ. Ranges that touch give a single-sample axis, and
//! disjoint ranges yield [`NetworkError::NoOverlap`]. Both axes must be
//! strictly increasing, like the source of [`Network::resample`].

use super::twoport::finite;
use super::{Complex, ComplexMatrix, ConversionStep, Network, NetworkError};

/// How [`Network::resample`] evaluates a frequency between two samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Interpolation {
    /// Linear interpolation of the real and the imaginary part of every entry
    /// between the two neighbouring samples.
    #[default]
    Linear,
}

/// The frequency range two networks both cover, and every sample of both
/// within it; see [`Network::common_axis`].
#[derive(Debug, Clone, PartialEq)]
pub struct CommonAxis {
    /// Lower bound of the shared frequency range, in hertz.
    pub start: f64,
    /// Upper bound of the shared frequency range, in hertz.
    pub stop: f64,
    /// Every sample frequency of both networks from `start` to `stop`, in
    /// strictly increasing order.
    pub frequencies: Vec<f64>,
}

/// The first sample of an axis that is not above the one before it. `==`
/// treats `0.0` and `−0.0` as the same frequency.
fn unsorted_sample(axis: &[f64]) -> Option<usize> {
    axis.windows(2)
        .position(|pair| pair[1] <= pair[0])
        .map(|sample| sample + 1)
}

/// `x + y` as the rounded sum and its exact rounding error (Knuth's two-sum).
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let sum = x + y;
    let shifted = sum - x;
    (sum, (x - (sum - shifted)) + (y - shifted))
}

/// The sum of `terms`, accurate even when they cancel: they are accumulated
/// without error into non-overlapping parts (Shewchuk's expansion), which are
/// then added from the smallest up.
fn accurate_sum<const N: usize>(terms: [f64; N]) -> f64 {
    let mut parts = [0.0; N];
    for (len, term) in terms.into_iter().enumerate() {
        let mut carry = term;
        for part in &mut parts[..len] {
            (carry, *part) = two_sum(carry, *part);
        }
        parts[len] = carry;
    }
    parts.iter().sum()
}

/// The distances from a frequency to the samples around it, each held without
/// rounding as a pair of terms, and the width of the interval. All are scaled
/// by one power of two that brings the width into `[1/2, 1)`, so that a
/// product with any finite value does not overflow.
struct Weights {
    to_below: [f64; 2],
    to_above: [f64; 2],
    width: f64,
}

impl Weights {
    fn new(below: f64, frequency: f64, above: f64) -> Self {
        let mut width = above - below;
        let mut to_below: [f64; 2] = two_sum(frequency, -below).into();
        let mut to_above: [f64; 2] = two_sum(above, -frequency).into();
        while width >= 1.0 || width < 0.5 {
            let factor = if width >= 1.0 { 0.5 } else { 2.0 };
            width *= factor;
            to_below = to_below.map(|term| term * factor);
            to_above = to_above.map(|term| term * factor);
        }
        Self {
            to_below,
            to_above,
            width,
        }
    }

    /// `(a·to_above + b·to_below) / width`, where `a` is the value at the
    /// sample below and `b` at the sample above. Fused multiply-add recovers
    /// the rounding error of each product, so the numerator keeps what
    /// cancels between the two samples.
    fn blend(&self, a: f64, b: f64) -> f64 {
        if a == b {
            return a;
        }
        let [p, q] = self.to_above.map(|weight| a * weight);
        let [r, s] = self.to_below.map(|weight| b * weight);
        accurate_sum([
            p,
            a.mul_add(self.to_above[0], -p),
            q,
            a.mul_add(self.to_above[1], -q),
            r,
            b.mul_add(self.to_below[0], -r),
            s,
            b.mul_add(self.to_below[1], -s),
        ]) / self.width
    }
}

/// The matrix at a stored `frequency`, otherwise the linear blend of its two
/// neighbours. `frequency` lies within `axis`, so that `below` exists unless
/// the stored matrix is returned.
fn linear(axis: &[f64], matrices: &[ComplexMatrix], frequency: f64) -> ComplexMatrix {
    let above = axis.partition_point(|&f| f < frequency);
    if axis[above] == frequency {
        return matrices[above].clone();
    }
    let below = above - 1;
    let weights = Weights::new(axis[below], frequency, axis[above]);
    matrices[below].zip_map(&matrices[above], |a, b| {
        Complex::new(weights.blend(a.re, b.re), weights.blend(a.im, b.im))
    })
}

impl Network {
    /// This network at the requested frequencies in hertz, by `method`; see
    /// the [module documentation](self).
    ///
    /// Ports and reference impedances are unchanged. The result takes the
    /// request as its axis, in the order given, and returns every frequency
    /// the network already samples as its stored matrix, exactly. A frequency
    /// outside the sampled range, a negative or non-finite one, an empty
    /// request and a source axis that is not strictly increasing are
    /// [`NetworkError::FrequencyRange`], [`NetworkError::FrequencyValue`],
    /// [`NetworkError::NoSamples`] and [`NetworkError::FrequencyOrder`].
    /// Nothing is extrapolated.
    pub fn resample(
        &self,
        frequencies: &[f64],
        method: Interpolation,
    ) -> Result<Network, NetworkError> {
        let axis = self.frequencies();
        if let Some(sample) = unsorted_sample(axis) {
            return Err(NetworkError::FrequencyOrder { sample });
        }
        if frequencies.is_empty() {
            return Err(NetworkError::NoSamples);
        }
        let lowest = axis[0];
        let highest = axis[axis.len() - 1];
        for (sample, &value) in frequencies.iter().enumerate() {
            if !value.is_finite() || value < 0.0 {
                return Err(NetworkError::FrequencyValue { sample, value });
            }
            if value < lowest || value > highest {
                return Err(NetworkError::FrequencyRange {
                    sample,
                    value,
                    lowest,
                    highest,
                });
            }
        }
        let matrices = frequencies
            .iter()
            .enumerate()
            .map(|(sample, &frequency)| {
                let matrix = match method {
                    Interpolation::Linear => linear(axis, &self.samples.matrices, frequency),
                };
                finite(matrix, ConversionStep::Resampling).map_err(|error| error.at_sample(sample))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Network::new(frequencies.to_vec(), self.references.clone(), matrices)
    }

    /// The frequency range this network and `other` both cover, and the axis
    /// of every sample of both within it; see the
    /// [module documentation](self).
    ///
    /// Both axes must be strictly increasing
    /// ([`NetworkError::FrequencyOrder`]) and the ranges must overlap or
    /// touch ([`NetworkError::NoOverlap`]). The port counts may differ.
    pub fn common_axis(&self, other: &Network) -> Result<CommonAxis, NetworkError> {
        let (ours, theirs) = (self.frequencies(), other.frequencies());
        for axis in [ours, theirs] {
            if let Some(sample) = unsorted_sample(axis) {
                return Err(NetworkError::FrequencyOrder { sample });
            }
        }
        let first = (ours[0], ours[ours.len() - 1]);
        let second = (theirs[0], theirs[theirs.len() - 1]);
        let start = first.0.max(second.0);
        let stop = first.1.min(second.1);
        if start > stop {
            return Err(NetworkError::NoOverlap { first, second });
        }
        // Both axes are strictly increasing, so a two-way merge keeps the
        // order and meets equal frequencies in the same step.
        let mut frequencies = Vec::with_capacity(ours.len() + theirs.len());
        let (mut i, mut j) = (0, 0);
        while let Some(next) = match (ours.get(i), theirs.get(j)) {
            (Some(&x), Some(&y)) => {
                if x == y {
                    i += 1;
                    j += 1;
                    Some(x)
                } else if x < y {
                    i += 1;
                    Some(x)
                } else {
                    j += 1;
                    Some(y)
                }
            }
            (Some(&x), None) => {
                i += 1;
                Some(x)
            }
            (None, Some(&y)) => {
                j += 1;
                Some(y)
            }
            (None, None) => None,
        } {
            if (start..=stop).contains(&next) {
                frequencies.push(next);
            }
        }
        Ok(CommonAxis {
            start,
            stop,
            frequencies,
        })
    }
}
