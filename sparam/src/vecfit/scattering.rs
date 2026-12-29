//! Rational scattering models and their direct fit; see the parent module
//! documentation.

use super::*;
use crate::network::Network;

/// Response peaks are taken as at least this fraction of the largest sample
/// magnitude when weighting a scattering fit.
const WEIGHT_FLOOR: f64 = 1e-6;

/// Which entries of `S` a direct scattering fit identifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reciprocity {
    /// The samples are symmetric within [`FitSettings::reciprocity_tolerance`]
    /// and `D` and every residue come out exactly symmetric. Asymmetric input
    /// is [`FitError::NonReciprocal`].
    Reciprocal,
    /// All `N²` entries are fitted independently and nothing is symmetrised.
    General,
}

/// A rational N-port scattering matrix `S(s) = D + Σ R_m/(s − p_m)` with one
/// real reference impedance per port, for the real power waves of
/// [`crate::network`]. Ports are in the order of the reference list.
///
/// The type holds any finite pole; [`Self::is_stable`] tells whether all of
/// them are in the open left half-plane, as those of a fit are.
///
/// A fit to passive data can exceed unit gain between samples or beyond the
/// measured band. [`crate::passivity::verify_scattering_passivity`] checks the
/// bounded-real condition from DC to infinity. Only [`crate::passivity::Verdict::Passive`]
/// establishes passivity within its dimensionless tolerance. Size and
/// numerical limits are documented in [`crate::passivity::scattering`].
#[derive(Debug, Clone, PartialEq)]
pub struct RationalScattering {
    poles: Vec<Complex<f64>>,
    residues: Vec<ComplexMatrix>,
    direct: RealMatrix,
    references: Vec<f64>,
}

impl RationalScattering {
    /// Validates and builds a model from its poles, residues, `D` and the
    /// per-port reference impedances in ohms.
    ///
    /// The rules are those of [`RationalAdmittance::new`], except that no
    /// matrix has to be symmetric and that there must be one finite, strictly
    /// positive reference per port. The poles are stored in the canonical
    /// order of the module documentation.
    pub fn new(
        poles: Vec<Complex<f64>>,
        residues: Vec<ComplexMatrix>,
        direct: RealMatrix,
        references: Vec<f64>,
    ) -> Result<Self, ModelError> {
        if poles.len() != residues.len() {
            return Err(ModelError::PoleCount {
                poles: poles.len(),
                residues: residues.len(),
            });
        }
        let ports = direct.nrows();
        if ports == 0 {
            return Err(ModelError::NoPorts);
        }
        if direct.ncols() != ports {
            return Err(shape_error(
                ports,
                direct.ncols(),
                ports,
                ModelMatrix::Direct,
            ));
        }
        for (pole, residue) in residues.iter().enumerate() {
            if residue.nrows() != ports || residue.ncols() != ports {
                return Err(shape_error(
                    residue.nrows(),
                    residue.ncols(),
                    ports,
                    ModelMatrix::Residue(pole),
                ));
            }
        }
        if references.len() != ports {
            return Err(ModelError::ReferenceCount {
                references: references.len(),
                ports,
            });
        }
        for (port, &value) in references.iter().enumerate() {
            if !value.is_finite() || value <= 0.0 {
                return Err(ModelError::Reference { port, value });
            }
        }
        for (pole, &value) in poles.iter().enumerate() {
            if !value.is_finite() {
                return Err(ModelError::PoleValue { pole, value });
            }
        }
        if let Some((row, column)) = find_entry(&direct, |value| !value.is_finite()) {
            return Err(ModelError::MatrixValue {
                matrix: ModelMatrix::Direct,
                row,
                column,
            });
        }
        for (pole, residue) in residues.iter().enumerate() {
            if let Some((row, column)) = find_entry(residue, |value| !value.is_finite()) {
                return Err(ModelError::MatrixValue {
                    matrix: ModelMatrix::Residue(pole),
                    row,
                    column,
                });
            }
        }
        let (poles, residues) = canonical_order(&poles, &residues)?;
        Ok(Self {
            poles,
            residues,
            direct,
            references,
        })
    }

    /// Number of ports `N`.
    pub fn ports(&self) -> usize {
        self.direct.nrows()
    }

    /// Poles in s⁻¹, in the canonical order of the module documentation.
    pub fn poles(&self) -> &[Complex<f64>] {
        &self.poles
    }

    /// Residue matrices in s⁻¹, one per pole in [`Self::poles`] order.
    pub fn residues(&self) -> &[ComplexMatrix] {
        &self.residues
    }

    /// The direct term `D`, the value of `S` at infinite frequency.
    pub fn direct(&self) -> &RealMatrix {
        &self.direct
    }

    /// Reference impedances in ohms, one per port.
    pub fn reference_impedances(&self) -> &[f64] {
        &self.references
    }

    /// Whether every pole has a strictly negative real part.
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|pole| pole.re < 0.0)
    }

    /// `S(s)` at a complex Laplace variable. An `s` equal to a pole gives
    /// entries that are not finite.
    pub fn evaluate_at(&self, s: Complex<f64>) -> ComplexMatrix {
        let mut scattering = self.direct.map(Complex::from);
        for (pole, residue) in self.poles.iter().zip(&self.residues) {
            let denominator = s - *pole;
            let squared = denominator.norm_sqr();
            if squared.is_normal() {
                scattering += residue * (denominator.conj() / squared);
            } else {
                // |s-p|² and even 1/(s-p) can be out of range while
                // R/(s-p) is finite. Scale numerator and denominator together.
                let scale = denominator.re.abs().max(denominator.im.abs());
                let inverse = (denominator / scale).inv();
                scattering.zip_apply(residue, |entry, r| *entry += (r / scale) * inverse);
            }
        }
        scattering
    }

    /// `S(j·2πf)` at a frequency in hertz.
    pub fn evaluate(&self, frequency: f64) -> ComplexMatrix {
        self.evaluate_at(Complex::new(0.0, 2.0 * std::f64::consts::PI * frequency))
    }

    /// Apply a real attenuation to all output coefficients of the model.
    pub(crate) fn scale_response(&mut self, factor: f64) {
        debug_assert!((0.0..=1.0).contains(&factor));
        self.direct.scale_mut(factor);
        for residue in &mut self.residues {
            residue.scale_mut(factor);
        }
    }

    /// The model sampled into a network with the model's references; see
    /// [`Network::new`] for the validation of the result.
    pub fn to_network(&self, frequencies: &[f64]) -> Result<Network, NetworkError> {
        let matrices = frequencies
            .iter()
            .map(|&frequency| self.evaluate(frequency))
            .collect();
        Network::new(frequencies.to_vec(), self.references.clone(), matrices)
    }
}

/// Identifies a stable rational scattering model directly from the `S` samples
/// of a network, with its reference impedances and port order; see the module
/// documentation for the algorithm, the sample requirements and the input
/// policy. No admittance or impedance matrix is formed. The result is a
/// deterministic function of the network, the settings and the mode.
///
/// Check the fitted model with [`crate::passivity::verify_scattering_passivity`]
/// when a continuous-frequency passivity verdict is needed.
///
/// # Examples
///
/// A shunt inductor is a short at DC, where it has no admittance:
///
/// ```
/// use sparam::network::{Complex, ComplexMatrix, Network};
/// use sparam::vecfit::{fit_scattering_direct, FitSettings, Reciprocity};
///
/// let (l, z0) = (5.0e-9, 50.0);
/// let frequencies: Vec<f64> = (0..20).map(|i| f64::from(i) * 2.0e8).collect();
/// let matrices = frequencies
///     .iter()
///     .map(|&f| {
///         let z = Complex::new(0.0, 2.0 * std::f64::consts::PI * f * l);
///         ComplexMatrix::from_element(1, 1, (z - z0) / (z + z0))
///     })
///     .collect();
/// let network = Network::new(frequencies, vec![z0], matrices).unwrap();
/// let settings = FitSettings {
///     real_poles: 1,
///     conjugate_pairs: 0,
///     max_iterations: 30,
///     tolerance: 1.0e-6,
///     reciprocity_tolerance: 1.0e-9,
/// };
///
/// let fit = fit_scattering_direct(&network, &settings, Reciprocity::Reciprocal).unwrap();
///
/// assert!((fit.model().poles()[0].re + z0 / l).abs() < 1.0e-3);
/// assert!(fit.rms_error() < 1.0e-9);
/// ```
pub fn fit_scattering_direct(
    network: &Network,
    settings: &FitSettings,
    reciprocity: Reciprocity,
) -> Result<FitResult<RationalScattering>, FitError> {
    validate_settings(settings)?;
    let form = Form {
        symmetry: match reciprocity {
            Reciprocity::Reciprocal => Some(settings.reciprocity_tolerance),
            Reciprocity::General => None,
        },
        proportional: false,
        weight_floor: WEIGHT_FLOOR,
    };
    let prepared = Prepared::new(network.frequencies(), network.matrices(), form)?;
    let (parts, iterations, pole_shift) = identify(&prepared, settings)?;
    let model = RationalScattering::new(
        parts.poles,
        parts.residues,
        parts.direct,
        network.reference_impedances().to_vec(),
    )
    .map_err(|_| FitError::NonFinite {
        step: FitStep::ResidueIdentification,
        iteration: iterations,
    })?;
    let rms_error = relative_rms_error(|s| model.evaluate_at(s), &prepared);
    Ok(FitResult {
        model,
        iterations,
        pole_shift,
        rms_error,
    })
}
