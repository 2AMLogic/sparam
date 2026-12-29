//! Fixed-pole passivity repair for rational scattering models.
//!
//! We use broadband model scaling, as described in Agilent's [*Broadband
//! SPICE Model Generator*, “Maximum model scaling”][scaling]. If the largest
//! singular value over all frequencies is `k > 1`, multiplying the response
//! by `1/k` brings the peak to unity. This changes every residue and the
//! direct term by the same fraction. It preserves the poles, real power-wave
//! references, conjugate pairs and any exact transpose symmetry.
//!
//! In exact arithmetic the peak spectral norm of the change to `S/k` is
//! `k − 1`, the lower bound from the triangle inequality for any unit-bounded
//! response. A large peak can still attenuate accurately fitted channels
//! and frequencies. The sampled error below measures that effect.
//!
//! [`verify_scattering_passivity`] supplies a *witness* gain `g`, which
//! can underestimate the peak. Each correction multiplies the current
//! coefficients by `1/g` and runs the continuous verifier again. This also
//! works with incomplete band lists and with feedthrough witnesses. A
//! successful result carries the verifier's [`Verdict::Passive`] under its
//! documented tolerance.
//!
//! [scaling]: https://edadownload.software.keysight.com/eedl/ads/2011/pdf/bbspice.pdf#page=19

use std::{borrow::Cow, fmt};

use super::{
    scattering::frobenius, verify_scattering_passivity, ScatteringPassivityReport, Verdict,
};
use crate::vecfit::RationalScattering;

/// Maximum number of coefficient updates in a scattering repair.
pub const MAX_SCATTERING_REPAIR_ITERATIONS: usize = 64;

/// A continuously verified scattering model and its changes from the input.
#[derive(Debug, Clone, PartialEq)]
pub struct ScatteringEnforcementResult {
    /// Corrected model in the original port order and references.
    pub model: RationalScattering,
    /// Continuous verification of `model`, with verdict [`Verdict::Passive`].
    pub report: ScatteringPassivityReport,
    /// Coefficient updates performed, zero for an already passive input.
    pub iterations: usize,
    /// Frobenius norm `sqrt(Σ_m Σ_ij |R'_m,ij − R_m,ij|²)` of the stacked
    /// residue changes in s⁻¹. Both conjugate poles count.
    pub residue_change: f64,
    /// Frobenius norm of the dimensionless direct-term change, `‖D' − D‖_F`.
    pub direct_change: f64,
    /// Maximum dimensionless `‖S'(j2πf) − S(j2πf)‖_F` over the supplied
    /// frequencies, or zero for an empty slice.
    pub max_sample_change: f64,
}

/// A failed scattering repair. Each error leaves the input model intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScatteringEnforcementError {
    /// The iteration cap is outside `1..=MAX_SCATTERING_REPAIR_ITERATIONS`.
    IterationLimit {
        /// Supplied iteration cap.
        limit: usize,
    },
    /// A sample frequency is negative or non-finite.
    InvalidFrequency {
        /// Zero-based position in the supplied frequencies.
        index: usize,
    },
    /// The verifier returned `Unstable`, `Unsupported` or `Inconclusive`.
    Verification {
        /// Updates already performed, zero when checking the input.
        iterations: usize,
        /// Verifier outcome, including the numerical reason for an inconclusive check.
        verdict: Verdict,
    },
    /// A violation was established without a representable gain witness.
    MissingWitness,
    /// The last permitted update still left a confirmed violation.
    NoConvergence {
        /// Number of updates performed.
        iterations: usize,
    },
    /// A coefficient norm or sampled response difference was outside the finite f64 range.
    ChangeOutOfRange,
}

impl fmt::Display for ScatteringEnforcementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IterationLimit { limit } => write!(
                f,
                "max_iterations must be in 1..={MAX_SCATTERING_REPAIR_ITERATIONS}, got {limit}"
            ),
            Self::InvalidFrequency { index } => write!(
                f,
                "sample frequency at index {index} must be finite and non-negative"
            ),
            Self::Verification {
                iterations,
                verdict,
            } => write!(
                f,
                "scattering passivity verification returned {verdict:?} after {iterations} updates"
            ),
            Self::MissingWitness => write!(
                f,
                "the verifier found a violation without a usable gain witness"
            ),
            Self::NoConvergence { iterations } => write!(
                f,
                "the scattering model still violates passivity after {iterations} updates"
            ),
            Self::ChangeOutOfRange => {
                write!(f, "the scattering model change exceeds the numerical range")
            }
        }
    }
}

impl std::error::Error for ScatteringEnforcementError {}

impl ScatteringEnforcementResult {
    fn measure_changes(
        &mut self,
        input: &RationalScattering,
        frequencies_hz: &[f64],
    ) -> Result<(), ScatteringEnforcementError> {
        for (after, before) in self.model.residues().iter().zip(input.residues()) {
            for (a, b) in after.iter().zip(before) {
                self.residue_change = self.residue_change.hypot((a - b).norm());
            }
        }
        for (after, before) in self.model.direct().iter().zip(input.direct()) {
            self.direct_change = self.direct_change.hypot(after - before);
        }
        if !self.residue_change.is_finite() || !self.direct_change.is_finite() {
            return Err(ScatteringEnforcementError::ChangeOutOfRange);
        }
        for &hz in frequencies_hz {
            let change = frobenius(&(self.model.evaluate(hz) - input.evaluate(hz)));
            if !change.is_finite() {
                return Err(ScatteringEnforcementError::ChangeOutOfRange);
            }
            self.max_sample_change = self.max_sample_change.max(change);
        }
        Ok(())
    }
}

/// Repairs a stable scattering model and measures the change on the supplied
/// fit frequencies in Hz. Frequencies may be in any order. An empty slice
/// skips the sampled measurement. The continuous test always includes DC,
/// the full finite axis and the direct term at infinity.
///
/// An already passive input is returned unchanged with all changes zero.
/// Each update is deterministic and needs one continuous verification in
/// addition to the initial check. The cap is `1..=MAX_SCATTERING_REPAIR_ITERATIONS`.
/// An inconclusive check at any iteration is a [`ScatteringEnforcementError::Verification`].
///
/// The verifier rejects a pencil order above [`super::MAX_STATES`] before
/// allocating any dense workspace or cloning the model. Its order is the
/// port count `N` for a constant, or `2N(P+1)` for `P > 0` poles. Outside
/// that check, the repair keeps one model copy and `O(N²)` sample workspace.
/// Frequencies are evaluated one at a time and no iteration history is stored.
///
/// ```
/// use sparam::passivity::{enforce_scattering_passivity, Verdict};
/// use sparam::spice::emit_scattering_subcircuit;
/// use sparam::vecfit::{RationalScattering, RealMatrix};
///
/// let input = RationalScattering::new(vec![], vec![],
///     RealMatrix::from_element(1, 1, 1.01), vec![50.0])?;
/// let repaired = enforce_scattering_passivity(&input, &[0.0, 1e9], 8)?;
/// assert_eq!(repaired.report.verdict, Verdict::Passive);
/// assert!((repaired.max_sample_change - 0.01).abs() < 1e-12);
/// let netlist = emit_scattering_subcircuit(&repaired.model, "one_port")?;
/// assert_eq!(netlist.lines().next(), Some(".SUBCKT one_port p1 ref"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn enforce_scattering_passivity(
    model: &RationalScattering,
    frequencies_hz: &[f64],
    max_iterations: usize,
) -> Result<ScatteringEnforcementResult, ScatteringEnforcementError> {
    use ScatteringEnforcementError as Error;

    if !(1..=MAX_SCATTERING_REPAIR_ITERATIONS).contains(&max_iterations) {
        return Err(Error::IterationLimit {
            limit: max_iterations,
        });
    }
    if let Some(index) = frequencies_hz
        .iter()
        .position(|&f| !f.is_finite() || f < 0.0)
    {
        return Err(Error::InvalidFrequency { index });
    }

    let mut candidate = Cow::Borrowed(model);
    let mut iterations = 0;
    let report = loop {
        let report = verify_scattering_passivity(&candidate);
        match report.verdict {
            Verdict::Passive => break report,
            Verdict::Violating => {
                if iterations == max_iterations {
                    return Err(Error::NoConvergence { iterations });
                }
                let witness = report.witness.ok_or(Error::MissingWitness)?;
                candidate.to_mut().scale_response(witness.gain.recip());
                iterations += 1;
            }
            verdict => {
                return Err(Error::Verification {
                    iterations,
                    verdict,
                })
            }
        }
    };

    let mut result = ScatteringEnforcementResult {
        model: candidate.into_owned(),
        report,
        iterations,
        residue_change: 0.0,
        direct_change: 0.0,
        max_sample_change: 0.0,
    };
    if iterations > 0 {
        result.measure_changes(model, frequencies_hz)?;
    }
    Ok(result)
}
