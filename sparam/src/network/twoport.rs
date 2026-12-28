//! Two-port chain (ABCD) and wave transfer (T) parameters, and the cascade,
//! series and parallel composition of two 2-ports.
//!
//! Waves, indexing and references are those of the [`network`](super) module.
//! Indices are 0-based; `S21` is `S[(1, 0)]`, and `Z1`, `Z2` are the references
//! of ports 0 and 1.
//!
//! # ABCD parameters
//!
//! ```text
//! [V1]   [A  B] [ V2]
//! [I1] = [C  D]·[−I2]
//! ```
//!
//! `I1` and `I2` flow *into* the network, so `−I2` is the current leaving port
//! 2 toward whatever follows (Pozar §4.4). The ABCD matrix of a chain is then
//! the product of the matrices of its stages. `A` and `D` are dimensionless,
//! `B` is in ohms and `C` in siemens. ABCD does not depend on the references;
//! converting to or from `S` does (Frickey; real references only). With the
//! normalized entries `a = A·√(Z2/Z1)`, `b = B/√(Z1·Z2)`, `c = C·√(Z1·Z2)`,
//! `d = D·√(Z1/Z2)` and `Σ = a + b + c + d`:
//!
//! ```text
//! a = ((1 + S11)(1 − S22) + S12·S21) / 2S21    S11 = ( a + b − c − d)/Σ
//! b = ((1 + S11)(1 + S22) − S12·S21) / 2S21    S12 = 2(ad − bc)/Σ
//! c = ((1 − S11)(1 − S22) − S12·S21) / 2S21    S21 = 2/Σ
//! d = ((1 − S11)(1 + S22) + S12·S21) / 2S21    S22 = (−a + b − c + d)/Σ
//! ```
//!
//! # T parameters
//!
//! ```text
//! [b1]   [T11  T12] [a2]
//! [a1] = [T21  T22]·[b2]
//! ```
//!
//! Port-1 waves, reflected first, on the left; port-2 waves, incident first, on
//! the right (Mavaddat). Other texts order the waves differently and so permute
//! the entries. With this ordering `T` of a chain is the product of the stage
//! matrices, *provided the two references at each joint are equal*.
//!
//! ```text
//! T = [S12·S21 − S11·S22   S11] / S21      S = [T12   T11·T22 − T12·T21] / T22
//!     [−S22                  1]                [1     −T21             ]
//! ```
//!
//! Both ABCD and T need forward transmission, `S21 ≠ 0`. Neither needs a `Z`
//! or `Y` matrix to exist: an ideal thru has neither and converts.
//!
//! # Composition
//!
//! All three operations take two 2-ports sampled at exactly the same
//! frequencies; nothing is interpolated or truncated.
//!
//! * [`Network::cascade`] joins port 1 of `self` to port 0 of `next`. The joint
//!   is a physical connection (same voltage, opposite currents), so the two
//!   facing references may differ: `next` is renormalized at the joint first.
//!   The result has port 0 of `self` and port 1 of `next`, with their
//!   references. It works on `S` directly and does not need `S21 ≠ 0`.
//! * [`Network::series`] is the series-series interconnection, `Z = Z_a + Z_b`.
//! * [`Network::parallel`] is the parallel (shunt-shunt) interconnection,
//!   `Y = Y_a + Y_b`.
//!
//! Series and parallel composition **assume that each port condition is
//! preserved** after interconnection: the current entering one terminal of a
//! port of either network leaves through the other terminal of that same port
//! (Pozar §4.4; the Brune test). Circulating currents, for instance between
//! two networks that both tie their terminals to a common ground through
//! different paths, break it, and a matrix cannot reveal that. Series
//! composition needs `Z` of both operands to exist and parallel composition
//! needs `Y`; otherwise the conversion's [`NetworkError::Singular`] is
//! returned. The result keeps the references of `self`.
//!
//! # References
//!
//! * D. M. Pozar, *Microwave Engineering*, 4th ed. Wiley, 2012, §4.3–4.4.
//! * D. A. Frickey, "Conversions between S, Z, Y, h, ABCD, and T parameters
//!   which are valid for complex source impedances," *IEEE Trans. Microw. Theory
//!   Techn.*, vol. 42, no. 2, pp. 205–211, 1994.
//! * R. Mavaddat, *Network Scattering Parameters*. World Scientific, 1996.

use libm::frexp;

use super::termination::connect;
use super::{
    geometric_mean, max_component, renormalize_s, s_to_y, s_to_z, scale_pow2, validate_matrix,
    validate_references, y_to_s, z_to_s, Complex, ComplexMatrix, ConversionStep, Network,
    NetworkError, ZERO,
};

const ONE: Complex<f64> = Complex::new(1.0, 0.0);

fn validate_two_port(matrix: &ComplexMatrix) -> Result<(), NetworkError> {
    let actual = validate_matrix(matrix)?;
    if actual == 2 {
        Ok(())
    } else {
        Err(NetworkError::PortCount {
            expected: 2,
            actual,
        })
    }
}

/// `numerator / denominator` for a nonzero denominator, scaled by a power of
/// two so that `|denominator|²` neither underflows nor overflows.
pub(super) fn quotient(numerator: Complex<f64>, denominator: Complex<f64>) -> Complex<f64> {
    let (_, exponent) = frexp(max_component(denominator));
    scale_pow2(numerator / scale_pow2(denominator, -exponent), -exponent)
}

pub(super) fn finite(
    matrix: ComplexMatrix,
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    if matrix.iter().all(|v| v.is_finite()) {
        Ok(matrix)
    } else {
        Err(NetworkError::NonFiniteResult { step, sample: None })
    }
}

fn divisor(value: Complex<f64>, step: ConversionStep) -> Result<Complex<f64>, NetworkError> {
    if value == ZERO {
        Err(NetworkError::Singular { step, sample: None })
    } else if value.is_finite() {
        Ok(value)
    } else {
        Err(NetworkError::NonFiniteResult { step, sample: None })
    }
}

fn matrix2(entries: [Complex<f64>; 4]) -> ComplexMatrix {
    ComplexMatrix::from_row_slice(2, 2, &entries)
}

/// Converts a 2-port scattering matrix to its ABCD matrix.
/// Fails with [`NetworkError::Singular`] when `S21 = 0`.
pub fn s_to_abcd(
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    validate_two_port(scattering)?;
    validate_references(references, 2)?;
    let step = ConversionStep::ScatteringToAbcd;
    let [s11, s12, s21, s22] = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|i| scattering[i]);
    let twice = divisor(s21 * 2.0, step)?;
    let through = s12 * s21;
    let a = quotient((ONE + s11) * (ONE - s22) + through, twice);
    let b = quotient((ONE + s11) * (ONE + s22) - through, twice);
    let c = quotient((ONE - s11) * (ONE - s22) - through, twice);
    let d = quotient((ONE - s11) * (ONE + s22) + through, twice);
    let (unit, exponent) = geometric_mean(references[0], references[1]);
    let ratio = references[0].sqrt() / references[1].sqrt();
    finite(
        matrix2([
            a * ratio,
            scale_pow2(b * unit, exponent),
            scale_pow2(c / unit, -exponent),
            d / ratio,
        ]),
        step,
    )
}

/// Converts an ABCD matrix to scattering parameters for the two references.
/// Fails with [`NetworkError::Singular`] when the denominator `Σ` of the
/// [module formulas](self) vanishes.
pub fn abcd_to_s(abcd: &ComplexMatrix, references: &[f64]) -> Result<ComplexMatrix, NetworkError> {
    validate_two_port(abcd)?;
    validate_references(references, 2)?;
    let step = ConversionStep::AbcdToScattering;
    let (unit, exponent) = geometric_mean(references[0], references[1]);
    let ratio = references[0].sqrt() / references[1].sqrt();
    let a = abcd[(0, 0)] / ratio;
    let b = scale_pow2(abcd[(0, 1)] / unit, -exponent);
    let c = scale_pow2(abcd[(1, 0)] * unit, exponent);
    let d = abcd[(1, 1)] * ratio;
    let sum = divisor(a + b + c + d, step)?;
    finite(
        matrix2([
            quotient(a + b - c - d, sum),
            quotient((a * d - b * c) * 2.0, sum),
            quotient(ONE * 2.0, sum),
            quotient(b - a - c + d, sum),
        ]),
        step,
    )
}

/// Converts a 2-port scattering matrix to its T matrix. `T` refers to the same
/// references as `S`. Fails with [`NetworkError::Singular`] when `S21 = 0`.
pub fn s_to_t(scattering: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    validate_two_port(scattering)?;
    let step = ConversionStep::ScatteringToTransfer;
    let [s11, s12, s21, s22] = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|i| scattering[i]);
    let s21 = divisor(s21, step)?;
    finite(
        matrix2([
            s12 - s11 * quotient(s22, s21),
            quotient(s11, s21),
            quotient(-s22, s21),
            quotient(ONE, s21),
        ]),
        step,
    )
}

/// Converts a T matrix to scattering parameters for the same references.
/// Fails with [`NetworkError::Singular`] when `T22 = 0`.
pub fn t_to_s(transfer: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    validate_two_port(transfer)?;
    let step = ConversionStep::TransferToScattering;
    let [t11, t12, t21, t22] = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|i| transfer[i]);
    let t22 = divisor(t22, step)?;
    finite(
        matrix2([
            quotient(t12, t22),
            t11 - t12 * quotient(t21, t22),
            quotient(ONE, t22),
            quotient(-t21, t22),
        ]),
        step,
    )
}

/// Converts an ABCD matrix to a T matrix for the two references, by way of `S`.
pub fn abcd_to_t(abcd: &ComplexMatrix, references: &[f64]) -> Result<ComplexMatrix, NetworkError> {
    s_to_t(&abcd_to_s(abcd, references)?)
}

/// Converts a T matrix for the two references to an ABCD matrix, by way of `S`.
pub fn t_to_abcd(
    transfer: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    s_to_abcd(&t_to_s(transfer)?, references)
}

impl Network {
    fn check_composable(&self, other: &Network) -> Result<(), NetworkError> {
        for network in [self, other] {
            if network.port_count() != 2 {
                return Err(NetworkError::PortCount {
                    expected: 2,
                    actual: network.port_count(),
                });
            }
        }
        let (ours, theirs) = (self.frequencies(), other.frequencies());
        let differing = ours.iter().zip(theirs).position(|(a, b)| a != b);
        let shorter = ours.len().min(theirs.len());
        match differing.or((ours.len() != theirs.len()).then_some(shorter)) {
            Some(sample) => Err(NetworkError::FrequencyAxis { sample }),
            None => Ok(()),
        }
    }

    fn compose(
        &self,
        other: &Network,
        references: Vec<f64>,
        operation: impl Fn(&ComplexMatrix, &ComplexMatrix) -> Result<ComplexMatrix, NetworkError>,
    ) -> Result<Network, NetworkError> {
        self.check_composable(other)?;
        let samples = self.samples.convert(|scattering, sample| {
            operation(scattering, &other.samples.matrices[sample])
                .map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references,
        })
    }

    /// Chains `next` after `self`: port 1 of `self` feeds port 0 of `next`.
    /// See the [module documentation](self). Fails with
    /// [`NetworkError::Singular`] when the reflections facing each other at the
    /// joint leave the wave there indeterminate (`S22·S11′ = 1`).
    /// If the facing references differ and `next` has no scattering matrix for
    /// the new one (possible only for an active network), the renormalization's
    /// [`NetworkError::Singular`] is returned.
    pub fn cascade(&self, next: &Network) -> Result<Network, NetworkError> {
        self.check_composable(next)?;
        let joint = self.references[1];
        let old = &next.references;
        let new = [joint, old[1]];
        let references = vec![self.references[0], old[1]];
        self.compose(next, references, |first, second| {
            let second = renormalize_s(second, old, &new)?;
            let mut both = ComplexMatrix::zeros(4, 4);
            both.view_mut((0, 0), (2, 2)).copy_from(first);
            both.view_mut((2, 2), (2, 2)).copy_from(&second);
            // The wave leaving either side of the joint enters the other.
            let swap = matrix2([ZERO, ONE, ONE, ZERO]);
            connect(&both, &[0, 3], &[1, 2], &swap, ConversionStep::Cascade)
        })
    }

    /// Series-series interconnection, `Z = Z_self + Z_other`, assuming the port
    /// condition. See the [module documentation](self).
    pub fn series(&self, other: &Network) -> Result<Network, NetworkError> {
        let references = &self.references;
        self.compose(other, references.clone(), |ours, theirs| {
            let sum = s_to_z(ours, references)? + s_to_z(theirs, &other.references)?;
            z_to_s(&finite(sum, ConversionStep::SeriesComposition)?, references)
        })
    }

    /// Parallel (shunt-shunt) interconnection, `Y = Y_self + Y_other`, assuming
    /// the port condition. See the [module documentation](self).
    pub fn parallel(&self, other: &Network) -> Result<Network, NetworkError> {
        let references = &self.references;
        self.compose(other, references.clone(), |ours, theirs| {
            let sum = s_to_y(ours, references)? + s_to_y(theirs, &other.references)?;
            y_to_s(
                &finite(sum, ConversionStep::ParallelComposition)?,
                references,
            )
        })
    }
}
