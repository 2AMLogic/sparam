//! Two-port noise: noise parameters, noise correlation matrices, spot noise
//! figure, noise circles and the composition of noisy 2-ports.
//!
//! Waves, indexing and references are those of the [`network`](super) module
//! and the interconnections those of [`twoport`](super::twoport). `Z1` is the
//! reference of port 0, the source port.
//!
//! # Spectral density convention
//!
//! Every correlation matrix `⟨x·x^H⟩` in this module is a **one-sided** density
//! per hertz of RMS phasors, in SI units. A resistor `R` at temperature `T` has
//! voltage noise `4·k_B·T·R`, and a passive network at `T` has
//!
//! ```text
//! C_Y = 2·k_B·T·(Y + Y^H)     C_Z = 2·k_B·T·(Z + Z^H)     C_S = k_B·T·(I − S·S^H)
//! ```
//!
//! (Bosma). The Hermitian part, not `Re(Y)`, is what holds for non-reciprocal
//! networks. Texts that use two-sided densities have half of every value here.
//! Noise factors are referred to `T_0 = 290 K` ([`T0_KELVIN`]).
//!
//! # Representations (Hillbrand and Russer)
//!
//! | matrix | noise sources | noisy network |
//! |---|---|---|
//! | `C_A` chain | `v_n`, `i_n` at port 0 | `[V1; I1] = ABCD·[V2; −I2] + [v_n; i_n]` |
//! | `C_Y` admittance | a current source at each port | `I = Y·V + i` |
//! | `C_Z` impedance | a voltage source at each port | `V = Z·I + v` |
//! | `C_S` wave | a wave leaving each port | `b = S·a + c` |
//!
//! `C_A` depends on neither reference. With `Y_opt = G_opt + j·B_opt` the
//! admittance of `Γ_opt` for the reference `Z1`,
//!
//! ```text
//! C_A = 4·k_B·T_0 · [ R_n                        (F_min − 1)/2 − R_n·Y_opt* ]
//!                   [ (F_min − 1)/2 − R_n·Y_opt  R_n·|Y_opt|²               ]
//! F(Y_s) = F_min + R_n·|Y_s − Y_opt|² / G_s
//! ```
//!
//! # Degenerate two-ports
//!
//! Not every positive semidefinite `C_A` has finite noise parameters.
//!
//! * A series resistor has `F_min = 1`, `R_n = R` and `Γ_opt = 1`, on the unit
//!   circle. The boundary `|Γ_opt| = 1` is physical when `F_min = 1`.
//! * A shunt resistor has `C_A = diag(0, ≠0)`: the best source is a short and
//!   `R_n = 0`, so no `(F_min, Γ_opt, R_n)` describes it.
//!   [`noise_parameters`] reports [`NetworkError::NoNoiseParameters`]; `C_A`
//!   itself, composition and [`NoisyTwoPort::noise_factor`] still work.
//! * A noiseless two-port, `C_A = 0`, has an arbitrary `Γ_opt`;
//!   [`noise_parameters`] returns `F_min = 1`, `Γ_opt = 0`, `R_n = 0`.
//!
//! # Composition
//!
//! [`NoisyTwoPort`] holds a network and one `C_A` per frequency. It needs
//! `S21 ≠ 0`, without which there is no chain representation. Operands must be
//! sampled at exactly the same frequencies; nothing is interpolated. Noise data
//! of a Touchstone file usually has its own frequencies, so bring the network
//! onto them with [`Network::resample`] first.
//!
//! ```text
//! cascade   C_A = C_A1 + A1·C_A2·A1^H       (A1 the ABCD matrix of stage 1)
//! series    C_Z = C_Z1 + C_Z2
//! parallel  C_Y = C_Y1 + C_Y2
//! ```
//!
//! Series and parallel composition assume the port condition, as
//! [`Network::series`] and [`Network::parallel`] do. A stage that carries no
//! noise data is not assumed to be noiseless or thermal: give it noise
//! explicitly, for a passive stage with [`NoisyTwoPort::passive`].
//!
//! # References
//!
//! * H. Hillbrand and P. H. Russer, "An efficient method for computer aided
//!   noise analysis of linear amplifier networks," *IEEE Trans. Circuits Syst.*,
//!   vol. CAS-23, no. 4, pp. 235–238, 1976.
//! * H. Bosma, "On the theory of linear noisy systems," Philips Research Reports
//!   Supplements, no. 10, 1967.
//! * D. M. Pozar, *Microwave Engineering*, 4th ed. Wiley, 2012, ch. 10 and §12.3.

use super::twoport::s_to_abcd;
use super::{
    s_to_y, s_to_z, validate_matrix, validate_references, Complex, ComplexMatrix, ConversionStep,
    Network, NetworkError, ZERO,
};
use crate::touchstone::NoisePoint;

/// Boltzmann constant in joules per kelvin.
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Reference noise temperature `T_0` in kelvin.
pub const T0_KELVIN: f64 = 290.0;

/// `4·k_B·T_0`, the unit of `C_A`, `C_Y` and `C_Z`.
const UNIT: f64 = 4.0 * BOLTZMANN * T0_KELVIN;

/// Slack of the physicality and passivity checks on normalized quantities.
const TOLERANCE: f64 = 1e-10;

/// Level below which a normalized quantity is rounding residue.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

const ONE: Complex<f64> = Complex::new(1.0, 0.0);

/// A circle of constant noise figure in the source reflection plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseCircle {
    /// Center, a source reflection coefficient for the port 0 reference.
    pub center: Complex<f64>,
    /// Radius in the same plane.
    pub radius: f64,
}

const NON_PHYSICAL: NetworkError = NetworkError::NonPhysicalNoise { sample: None };

fn non_finite() -> NetworkError {
    NetworkError::NonFiniteResult {
        step: ConversionStep::NoiseCorrelation,
        sample: None,
    }
}

fn two_port(matrix: &ComplexMatrix) -> Result<(), NetworkError> {
    match validate_matrix(matrix)? {
        2 => Ok(()),
        actual => Err(NetworkError::PortCount {
            expected: 2,
            actual,
        }),
    }
}

fn matrix2(entries: [Complex<f64>; 4]) -> ComplexMatrix {
    ComplexMatrix::from_row_slice(2, 2, &entries)
}

fn finite(matrix: ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    if matrix.iter().all(|v| v.is_finite()) {
        Ok(matrix)
    } else {
        Err(non_finite())
    }
}

/// `T·C·T^H`, made exactly Hermitian.
fn congruence(t: &ComplexMatrix, c: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    let product = t * c * t.adjoint();
    finite((&product + product.adjoint()).unscale(2.0))
}

// ---------------------------------------------------------------------------
// Noise parameters
// ---------------------------------------------------------------------------

/// `F_min` as a linear factor, after validating one sample.
fn checked(point: &NoisePoint, reference: f64) -> Result<f64, NetworkError> {
    validate_references(&[reference], 1)?;
    let NoisePoint {
        nf_min_db,
        gamma_opt,
        rn_ohms,
        ..
    } = *point;
    if !(nf_min_db.is_finite() && gamma_opt.is_finite() && rn_ohms.is_finite()) {
        return Err(NON_PHYSICAL);
    }
    let factor = 10f64.powf(nf_min_db / 10.0);
    if !factor.is_finite() {
        return Err(non_finite());
    }
    let excess = factor - 1.0;
    let rn = rn_ohms / reference;
    if excess < -TOLERANCE || rn < 0.0 || gamma_opt.norm() > 1.0 + TOLERANCE {
        return Err(NON_PHYSICAL);
    }
    // 4·R_n·G_opt ≥ F_min − 1, multiplied through by |1 + Γ_opt|².
    let weight = (ONE + gamma_opt).norm_sqr();
    // A short as the optimum source leaves no finite C_A for any R_n > 0.
    if weight == 0.0 && rn > 0.0 {
        return Err(NON_PHYSICAL);
    }
    let available = 4.0 * rn * (1.0 - gamma_opt.norm_sqr());
    if available < excess * weight - TOLERANCE * (1.0 + excess) {
        return Err(NON_PHYSICAL);
    }
    Ok(factor.max(1.0))
}

/// Checks that one noise sample is physical for the port 0 reference:
/// `F_min ≥ 1`, `R_n ≥ 0`, `|Γ_opt| ≤ 1` and `4·R_n·G_opt ≥ F_min − 1`, which
/// together are positive semidefiniteness of `C_A`. `Γ_opt = −1` with `R_n > 0`
/// is rejected too: it has no finite `C_A`. Fails with
/// [`NetworkError::NonPhysicalNoise`].
pub fn check_noise_point(point: &NoisePoint, reference: f64) -> Result<(), NetworkError> {
    checked(point, reference).map(drop)
}

/// Re-expresses `Γ_opt` of a sample given for the port 0 reference `from` for
/// the reference `to`. `F_min` and `R_n` do not depend on the reference.
pub fn renormalize_noise_point(
    point: &NoisePoint,
    from: f64,
    to: f64,
) -> Result<NoisePoint, NetworkError> {
    validate_references(&[to], 1)?;
    checked(point, from)?;
    // ρ = (to − from)/(to + from), scaled so that the sum cannot overflow.
    let scale = from.max(to);
    let rho = (to / scale - from / scale) / (to / scale + from / scale);
    let gamma_opt = (point.gamma_opt - rho) / (ONE - point.gamma_opt * rho);
    if !gamma_opt.is_finite() {
        return Err(non_finite());
    }
    Ok(NoisePoint {
        gamma_opt,
        ..*point
    })
}

/// The chain correlation matrix `C_A` of one noise sample given for the port 0
/// reference. A sample with `R_n = 0` and `F_min = 1` is noiseless. An
/// unphysical sample is [`NetworkError::NonPhysicalNoise`].
pub fn chain_correlation(
    point: &NoisePoint,
    reference: f64,
) -> Result<ComplexMatrix, NetworkError> {
    let factor = checked(point, reference)?;
    let rn = point.rn_ohms;
    if rn == 0.0 {
        return Ok(ComplexMatrix::zeros(2, 2));
    }
    let gamma = point.gamma_opt;
    let weight = (ONE + gamma).norm_sqr();
    let y = Complex::new((1.0 - gamma.norm_sqr()).max(0.0), -2.0 * gamma.im)
        .unscale(weight)
        .unscale(reference);
    let cross = Complex::from((factor - 1.0) / 2.0) - y.conj() * rn;
    finite(
        matrix2([
            Complex::from(rn),
            cross,
            cross.conj(),
            Complex::from(rn * y.norm_sqr()),
        ]) * Complex::from(UNIT),
    )
}

/// `C_A` made dimensionless with the port 0 reference and validated:
/// `(m11, m12, m22, scale)`.
fn normalized_chain(
    chain: &ComplexMatrix,
    reference: f64,
) -> Result<(f64, Complex<f64>, f64, f64), NetworkError> {
    two_port(chain)?;
    validate_references(&[reference], 1)?;
    let m11 = chain[(0, 0)].re / UNIT / reference;
    let m22 = chain[(1, 1)].re / UNIT * reference;
    let m12 = (chain[(0, 1)] + chain[(1, 0)].conj()).unscale(2.0 * UNIT);
    let scale = (m11.abs() + m22.abs() + 2.0 * m12.norm()).max(1.0);
    if !scale.is_finite() {
        return Err(non_finite());
    }
    let slack = TOLERANCE * scale;
    let skew = [
        chain[(0, 0)].im / UNIT / reference,
        chain[(1, 1)].im / UNIT * reference,
        (chain[(0, 1)] - chain[(1, 0)].conj()).norm() / UNIT,
    ];
    if skew.iter().any(|v| v.abs() > slack)
        || m11 < -slack
        || m22 < -slack
        || m11 * m22 - m12.norm_sqr() < -slack * scale
    {
        return Err(NON_PHYSICAL);
    }
    Ok((m11, m12, m22, scale))
}

/// The noise parameters of a chain correlation matrix, `Γ_opt` referred to the
/// port 0 reference. `frequency_hz` only labels the result.
///
/// Fails with [`NetworkError::NonPhysicalNoise`] if the matrix is not Hermitian
/// positive semidefinite and with [`NetworkError::NoNoiseParameters`] for
/// `R_n = 0` with a nonzero `C_A[(1, 1)]`; see the [module documentation](self).
pub fn noise_parameters(
    chain: &ComplexMatrix,
    reference: f64,
    frequency_hz: f64,
) -> Result<NoisePoint, NetworkError> {
    let (m11, m12, m22, scale) = normalized_chain(chain, reference)?;
    let residue = ROUNDING * scale;
    if m11 <= residue {
        if m22 > residue {
            return Err(NetworkError::NoNoiseParameters { sample: None });
        }
        return Ok(NoisePoint {
            frequency_hz,
            nf_min_db: 0.0,
            gamma_opt: ZERO,
            rn_ohms: 0.0,
        });
    }
    let snap = |value: f64, level: f64| if value.abs() <= level { 0.0 } else { value };
    let determinant = snap(m11 * m22 - m12.norm_sqr(), residue * m11.max(m22)).max(0.0);
    let real = snap(m12.re, residue);
    let y = Complex::new((determinant.sqrt() / m11).hypot(real / m11), m12.im / m11);
    let excess = (2.0 * (real + m11 * y.re)).max(0.0);
    let gamma_opt = (ONE - y) / (ONE + y);
    let point = NoisePoint {
        frequency_hz,
        nf_min_db: 10.0 * excess.ln_1p() / std::f64::consts::LN_10,
        gamma_opt,
        rn_ohms: m11 * reference,
    };
    if point.nf_min_db.is_finite() && gamma_opt.is_finite() && point.rn_ohms.is_finite() {
        Ok(point)
    } else {
        Err(non_finite())
    }
}

/// `Re(Y_s)` and `Y_s`, both times the reference, of a passive source.
fn source_admittance(source_reflection: Complex<f64>) -> Result<(f64, Complex<f64>), NetworkError> {
    let magnitude = source_reflection.norm();
    let conductance = (1.0 - magnitude) * (1.0 + magnitude);
    if !source_reflection.is_finite() || conductance <= 0.0 {
        return Err(NetworkError::SourceReflection { magnitude });
    }
    let weight = (ONE + source_reflection).norm_sqr();
    let y = Complex::new(conductance, -2.0 * source_reflection.im).unscale(weight);
    Ok((y.re, y))
}

/// Noise factor `F` (linear) of a noise sample with a source of reflection
/// coefficient `Γ_s`, `|Γ_s| < 1`, both for the port 0 reference.
pub fn noise_factor(
    point: &NoisePoint,
    reference: f64,
    source_reflection: Complex<f64>,
) -> Result<f64, NetworkError> {
    let minimum = checked(point, reference)?;
    let (_, source) = source_admittance(source_reflection)?;
    if point.rn_ohms == 0.0 {
        return Ok(minimum);
    }
    // F = F_min + 4·r_n·|Γ_s − Γ_opt|² / ((1 − |Γ_s|²)·|1 + Γ_opt|²).
    let gamma = point.gamma_opt;
    let weight = (ONE + gamma).norm_sqr();
    let distance = (source_reflection - gamma).norm_sqr();
    let conductance = source.re * (ONE + source_reflection).norm_sqr();
    let factor = minimum + 4.0 * point.rn_ohms / reference * distance / (conductance * weight);
    if factor.is_finite() {
        Ok(factor)
    } else {
        Err(non_finite())
    }
}

/// Noise figure `10·log10 F` in dB; see [`noise_factor`].
pub fn noise_figure_db(
    point: &NoisePoint,
    reference: f64,
    source_reflection: Complex<f64>,
) -> Result<f64, NetworkError> {
    Ok(10.0 * noise_factor(point, reference, source_reflection)?.log10())
}

/// The circle of source reflections that give the noise figure `nf_db`.
///
/// Fails with [`NetworkError::NoNoiseCircle`] when `nf_db` is below the minimum
/// noise figure, or when `R_n = 0`: the noise figure then does not depend on the
/// source, so no circle describes its level set.
pub fn noise_circle(
    point: &NoisePoint,
    reference: f64,
    nf_db: f64,
) -> Result<NoiseCircle, NetworkError> {
    let minimum = checked(point, reference)?;
    let none = NetworkError::NoNoiseCircle {
        nf_db,
        nf_min_db: point.nf_min_db,
    };
    let factor = 10f64.powf(nf_db / 10.0);
    let gamma = point.gamma_opt;
    let weight = (ONE + gamma).norm_sqr();
    if !factor.is_finite()
        || factor < minimum * (1.0 - ROUNDING)
        || point.rn_ohms == 0.0
        || weight == 0.0
    {
        return Err(none);
    }
    let n = (factor - minimum).max(0.0) * weight * reference / (4.0 * point.rn_ohms);
    // t = 1/(1 + N) stays finite for any N ≥ 0.
    let t = (1.0 + n).recip();
    let radius = ((1.0 - t) * (1.0 - gamma.norm_sqr() * t)).max(0.0).sqrt();
    Ok(NoiseCircle {
        center: gamma * t,
        radius,
    })
}

// ---------------------------------------------------------------------------
// Correlation matrix conversions
// ---------------------------------------------------------------------------

/// `C_Y` from `C_A` for the admittance matrix `Y` of the same two-port.
pub fn chain_to_admittance_correlation(
    chain: &ComplexMatrix,
    admittance: &ComplexMatrix,
) -> Result<ComplexMatrix, NetworkError> {
    two_port(chain)?;
    two_port(admittance)?;
    let t = matrix2([-admittance[(0, 0)], ONE, -admittance[(1, 0)], ZERO]);
    congruence(&t, chain)
}

/// `C_A` from `C_Y`. Fails with [`NetworkError::Singular`] when `Y21 = 0`.
pub fn admittance_to_chain_correlation(
    correlation: &ComplexMatrix,
    admittance: &ComplexMatrix,
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(admittance)?;
    let y21 = admittance[(1, 0)];
    if y21 == ZERO {
        return Err(NetworkError::Singular {
            step: ConversionStep::AdmittanceToChain,
            sample: None,
        });
    }
    let t = matrix2([ZERO, -ONE / y21, ONE, -admittance[(0, 0)] / y21]);
    congruence(&t, correlation)
}

/// `C_Z` from `C_A` for the impedance matrix `Z` of the same two-port.
pub fn chain_to_impedance_correlation(
    chain: &ComplexMatrix,
    impedance: &ComplexMatrix,
) -> Result<ComplexMatrix, NetworkError> {
    two_port(chain)?;
    two_port(impedance)?;
    let t = matrix2([ONE, -impedance[(0, 0)], ZERO, -impedance[(1, 0)]]);
    congruence(&t, chain)
}

/// `C_A` from `C_Z`. Fails with [`NetworkError::Singular`] when `Z21 = 0`.
pub fn impedance_to_chain_correlation(
    correlation: &ComplexMatrix,
    impedance: &ComplexMatrix,
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(impedance)?;
    let z21 = impedance[(1, 0)];
    if z21 == ZERO {
        return Err(NetworkError::Singular {
            step: ConversionStep::ImpedanceToChain,
            sample: None,
        });
    }
    let t = matrix2([ONE, -impedance[(0, 0)] / z21, ZERO, -ONE / z21]);
    congruence(&t, correlation)
}

/// `C_S` from `C_A` for the scattering matrix and references of the same
/// two-port.
pub fn chain_to_wave_correlation(
    chain: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(chain)?;
    two_port(scattering)?;
    validate_references(references, 2)?;
    let z = references[0];
    let (s11, s21) = (scattering[(0, 0)], scattering[(1, 0)]);
    let t = matrix2([ONE - s11, -(ONE + s11) * z, -s21, -s21 * z]).unscale(2.0 * z.sqrt());
    congruence(&t, chain)
}

/// `C_A` from `C_S`. Fails with [`NetworkError::Singular`] when `S21 = 0`.
pub fn wave_to_chain_correlation(
    correlation: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(scattering)?;
    validate_references(references, 2)?;
    let (s11, s21) = (scattering[(0, 0)], scattering[(1, 0)]);
    if s21 == ZERO {
        return Err(NetworkError::Singular {
            step: ConversionStep::ScatteringToAbcd,
            sample: None,
        });
    }
    let root = Complex::from(references[0].sqrt());
    let t = matrix2([
        root,
        -root * (ONE + s11) / s21,
        -ONE / root,
        -(ONE - s11) / s21 / root,
    ]);
    congruence(&t, correlation)
}

fn root_diagonal(references: &[f64]) -> (ComplexMatrix, ComplexMatrix) {
    let diagonal = |f: fn(f64) -> f64| {
        matrix2([
            Complex::from(f(references[0])),
            ZERO,
            ZERO,
            Complex::from(f(references[1])),
        ])
    };
    (diagonal(f64::sqrt), diagonal(|z| z.sqrt().recip()))
}

/// `C_S` from `C_Y`. Needs `Y` to exist, but not `S21 ≠ 0`.
pub fn admittance_to_wave_correlation(
    correlation: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(scattering)?;
    validate_references(references, 2)?;
    let (root, _) = root_diagonal(references);
    let t = (ComplexMatrix::identity(2, 2) + scattering) * root * Complex::from(-0.5);
    congruence(&t, correlation)
}

/// `C_Y` from `C_S`. Fails with [`NetworkError::Singular`] when `Y` does not
/// exist.
pub fn wave_to_admittance_correlation(
    correlation: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(scattering)?;
    let admittance = s_to_y(scattering, references)?;
    let (root, inverse) = root_diagonal(references);
    congruence(&(inverse + admittance * root), correlation)
}

/// `C_S` from `C_Z`. Needs `Z` to exist, but not `S21 ≠ 0`.
pub fn impedance_to_wave_correlation(
    correlation: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(scattering)?;
    validate_references(references, 2)?;
    let (_, inverse) = root_diagonal(references);
    let t = (ComplexMatrix::identity(2, 2) - scattering) * inverse * Complex::from(0.5);
    congruence(&t, correlation)
}

/// `C_Z` from `C_S`. Fails with [`NetworkError::Singular`] when `Z` does not
/// exist.
pub fn wave_to_impedance_correlation(
    correlation: &ComplexMatrix,
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    two_port(correlation)?;
    two_port(scattering)?;
    let impedance = s_to_z(scattering, references)?;
    let (root, inverse) = root_diagonal(references);
    congruence(&(root + impedance * inverse), correlation)
}

// ---------------------------------------------------------------------------
// Passive thermal noise
// ---------------------------------------------------------------------------

fn check_temperature(kelvin: f64) -> Result<(), NetworkError> {
    if kelvin.is_finite() && kelvin >= 0.0 {
        Ok(())
    } else {
        Err(NetworkError::TemperatureValue { value: kelvin })
    }
}

/// Fails unless the Hermitian 2×2 matrix is positive semidefinite within
/// `TOLERANCE` of its own scale (at least 1).
fn check_dissipative(h: &ComplexMatrix) -> Result<(), NetworkError> {
    let (a, b, d) = (h[(0, 0)].re, h[(0, 1)], h[(1, 1)].re);
    let scale = (a.abs() + d.abs() + 2.0 * b.norm()).max(1.0);
    let slack = TOLERANCE * scale;
    if a >= -slack && d >= -slack && a * d - b.norm_sqr() >= -slack * scale {
        Ok(())
    } else {
        Err(NetworkError::NonPassive { sample: None })
    }
}

/// `C_S = k_B·T·(I − S·S^H)` of a passive two-port at `kelvin`. Fails with
/// [`NetworkError::NonPassive`] when `I − S·S^H` is not positive semidefinite.
pub fn thermal_wave_correlation(
    scattering: &ComplexMatrix,
    kelvin: f64,
) -> Result<ComplexMatrix, NetworkError> {
    two_port(scattering)?;
    check_temperature(kelvin)?;
    let product = scattering * scattering.adjoint();
    let loss = finite(ComplexMatrix::identity(2, 2) - &product)?;
    check_dissipative(&loss)?;
    finite((&loss + loss.adjoint()) * Complex::from(0.5 * BOLTZMANN * kelvin))
}

fn thermal_immittance(matrix: &ComplexMatrix, kelvin: f64) -> Result<ComplexMatrix, NetworkError> {
    two_port(matrix)?;
    check_temperature(kelvin)?;
    let hermitian = finite(matrix + matrix.adjoint())?;
    // Siemens or ohms have no natural unit here, so scale by the matrix.
    let peak = matrix.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if peak > 0.0 {
        check_dissipative(&hermitian.unscale(peak))?;
    }
    finite(hermitian * Complex::from(2.0 * BOLTZMANN * kelvin))
}

/// `C_Y = 2·k_B·T·(Y + Y^H)` of a passive two-port at `kelvin`. Fails with
/// [`NetworkError::NonPassive`] when `Y + Y^H` is not positive semidefinite.
pub fn thermal_admittance_correlation(
    admittance: &ComplexMatrix,
    kelvin: f64,
) -> Result<ComplexMatrix, NetworkError> {
    thermal_immittance(admittance, kelvin)
}

/// `C_Z = 2·k_B·T·(Z + Z^H)` of a passive two-port at `kelvin`. Fails with
/// [`NetworkError::NonPassive`] when `Z + Z^H` is not positive semidefinite.
pub fn thermal_impedance_correlation(
    impedance: &ComplexMatrix,
    kelvin: f64,
) -> Result<ComplexMatrix, NetworkError> {
    thermal_immittance(impedance, kelvin)
}

// ---------------------------------------------------------------------------
// Noisy two-ports
// ---------------------------------------------------------------------------

/// A two-port network with its chain correlation matrix `C_A` at every
/// frequency sample. See the [module documentation](self).
#[derive(Debug, Clone, PartialEq)]
pub struct NoisyTwoPort {
    network: Network,
    chain: Vec<ComplexMatrix>,
}

impl NoisyTwoPort {
    /// Attaches noise parameters, `Γ_opt` referred to the port 0 reference of
    /// `network`. There must be one physical sample per network frequency, at
    /// exactly that frequency.
    pub fn new(network: Network, noise: &[NoisePoint]) -> Result<Self, NetworkError> {
        check_chain_network(&network)?;
        let frequencies = network.frequencies();
        let mismatch = frequencies
            .iter()
            .zip(noise)
            .position(|(&f, point)| f != point.frequency_hz)
            .or_else(|| {
                (frequencies.len() != noise.len()).then(|| frequencies.len().min(noise.len()))
            });
        if let Some(sample) = mismatch {
            return Err(NetworkError::FrequencyAxis { sample });
        }
        let reference = network.reference_impedances()[0];
        let chain = noise
            .iter()
            .enumerate()
            .map(|(sample, point)| {
                chain_correlation(point, reference).map_err(|e| e.at_sample(sample))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { network, chain })
    }

    /// Attaches chain correlation matrices `C_A`, one per frequency sample.
    pub fn from_chain_correlations(
        network: Network,
        chain: Vec<ComplexMatrix>,
    ) -> Result<Self, NetworkError> {
        check_chain_network(&network)?;
        if chain.len() != network.sample_count() {
            return Err(NetworkError::SampleCount {
                frequencies: network.sample_count(),
                matrices: chain.len(),
            });
        }
        let reference = network.reference_impedances()[0];
        for (sample, matrix) in chain.iter().enumerate() {
            normalized_chain(matrix, reference).map_err(|e| e.at_sample(sample))?;
        }
        Ok(Self { network, chain })
    }

    /// The thermal noise of a passive two-port at the physical temperature
    /// `kelvin`. Non-reciprocal networks are allowed; a network that is not
    /// passive at some sample is [`NetworkError::NonPassive`].
    pub fn passive(network: Network, kelvin: f64) -> Result<Self, NetworkError> {
        check_chain_network(&network)?;
        check_temperature(kelvin)?;
        let references = network.reference_impedances();
        let chain = network
            .matrices()
            .iter()
            .enumerate()
            .map(|(sample, s)| {
                thermal_wave_correlation(s, kelvin)
                    .and_then(|c| wave_to_chain_correlation(&c, s, references))
                    .map_err(|e| e.at_sample(sample))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { network, chain })
    }

    /// The network.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// `C_A` of every frequency sample.
    pub fn chain_correlations(&self) -> &[ComplexMatrix] {
        &self.chain
    }

    /// Noise parameters of every sample, `Γ_opt` referred to the port 0
    /// reference. Fails as [`noise_parameters`] does.
    pub fn noise_points(&self) -> Result<Vec<NoisePoint>, NetworkError> {
        (0..self.chain.len())
            .map(|sample| self.noise_point(sample))
            .collect()
    }

    fn check_sample(&self, sample: usize) -> Result<(), NetworkError> {
        if sample < self.chain.len() {
            Ok(())
        } else {
            Err(NetworkError::SampleIndex {
                sample,
                sample_count: self.chain.len(),
            })
        }
    }

    /// Noise parameters of one sample.
    pub fn noise_point(&self, sample: usize) -> Result<NoisePoint, NetworkError> {
        self.check_sample(sample)?;
        noise_parameters(
            &self.chain[sample],
            self.network.reference_impedances()[0],
            self.network.frequencies()[sample],
        )
        .map_err(|e| e.at_sample(sample))
    }

    /// Noise factor `F` (linear) of one sample with a source of reflection
    /// coefficient `Γ_s`, `|Γ_s| < 1`, for the port 0 reference. Works from
    /// `C_A`, so also where no finite noise parameters exist.
    pub fn noise_factor(
        &self,
        sample: usize,
        source_reflection: Complex<f64>,
    ) -> Result<f64, NetworkError> {
        self.check_sample(sample)?;
        let reference = self.network.reference_impedances()[0];
        let (conductance, y) = source_admittance(source_reflection)?;
        let (m11, m12, m22, _) =
            normalized_chain(&self.chain[sample], reference).map_err(|e| e.at_sample(sample))?;
        let added = m22 + y.norm_sqr() * m11 + 2.0 * (y * m12).re;
        let factor = 1.0 + added.max(0.0) / conductance;
        if factor.is_finite() {
            Ok(factor)
        } else {
            Err(non_finite().at_sample(sample))
        }
    }

    /// Noise figure in dB of one sample; see [`Self::noise_factor`].
    pub fn noise_figure_db(
        &self,
        sample: usize,
        source_reflection: Complex<f64>,
    ) -> Result<f64, NetworkError> {
        Ok(10.0 * self.noise_factor(sample, source_reflection)?.log10())
    }

    /// The constant-noise-figure circle of one sample; see [`noise_circle`].
    pub fn noise_circle(&self, sample: usize, nf_db: f64) -> Result<NoiseCircle, NetworkError> {
        noise_circle(
            &self.noise_point(sample)?,
            self.network.reference_impedances()[0],
            nf_db,
        )
    }

    /// The same two-port with new references. `C_A` does not change; `Γ_opt`
    /// follows the port 0 reference.
    pub fn renormalize(&self, references: &[f64]) -> Result<Self, NetworkError> {
        let network = self.network.renormalize(references)?;
        check_chain_network(&network)?;
        Ok(Self {
            network,
            chain: self.chain.clone(),
        })
    }

    /// Chains `next` after `self`; see [`Network::cascade`].
    pub fn cascade(&self, next: &NoisyTwoPort) -> Result<Self, NetworkError> {
        let network = self.network.cascade(&next.network)?;
        check_chain_network(&network)?;
        let references = self.network.reference_impedances();
        let chain = self
            .network
            .matrices()
            .iter()
            .enumerate()
            .map(|(sample, s)| {
                let abcd = s_to_abcd(s, references).map_err(|e| e.at_sample(sample))?;
                let referred =
                    congruence(&abcd, &next.chain[sample]).map_err(|e| e.at_sample(sample))?;
                finite(&self.chain[sample] + referred).map_err(|e| e.at_sample(sample))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { network, chain })
    }

    /// Series-series interconnection; see [`Network::series`].
    pub fn series(&self, other: &NoisyTwoPort) -> Result<Self, NetworkError> {
        let network = self.network.series(&other.network)?;
        check_chain_network(&network)?;
        self.sum(other, network, |a, b, sample| {
            let z1 = s_to_z(a, self.network.reference_impedances())?;
            let z2 = s_to_z(b, other.network.reference_impedances())?;
            let c1 = chain_to_impedance_correlation(&self.chain[sample], &z1)?;
            let c2 = chain_to_impedance_correlation(&other.chain[sample], &z2)?;
            impedance_to_chain_correlation(&finite(c1 + c2)?, &finite(z1 + z2)?)
        })
    }

    /// Parallel (shunt-shunt) interconnection; see [`Network::parallel`].
    pub fn parallel(&self, other: &NoisyTwoPort) -> Result<Self, NetworkError> {
        let network = self.network.parallel(&other.network)?;
        check_chain_network(&network)?;
        self.sum(other, network, |a, b, sample| {
            let y1 = s_to_y(a, self.network.reference_impedances())?;
            let y2 = s_to_y(b, other.network.reference_impedances())?;
            let c1 = chain_to_admittance_correlation(&self.chain[sample], &y1)?;
            let c2 = chain_to_admittance_correlation(&other.chain[sample], &y2)?;
            admittance_to_chain_correlation(&finite(c1 + c2)?, &finite(y1 + y2)?)
        })
    }

    fn sum(
        &self,
        other: &NoisyTwoPort,
        network: Network,
        chain: impl Fn(&ComplexMatrix, &ComplexMatrix, usize) -> Result<ComplexMatrix, NetworkError>,
    ) -> Result<Self, NetworkError> {
        let chain = self
            .network
            .matrices()
            .iter()
            .zip(other.network.matrices())
            .enumerate()
            .map(|(sample, (a, b))| chain(a, b, sample).map_err(|e| e.at_sample(sample)))
            .collect::<Result<_, _>>()?;
        Ok(Self { network, chain })
    }
}

/// Two ports and `S21 ≠ 0` at every sample.
fn check_chain_network(network: &Network) -> Result<(), NetworkError> {
    if network.port_count() != 2 {
        return Err(NetworkError::PortCount {
            expected: 2,
            actual: network.port_count(),
        });
    }
    match network.matrices().iter().position(|s| s[(1, 0)] == ZERO) {
        Some(sample) => Err(NetworkError::Singular {
            step: ConversionStep::ScatteringToAbcd,
            sample: Some(sample),
        }),
        None => Ok(()),
    }
}
