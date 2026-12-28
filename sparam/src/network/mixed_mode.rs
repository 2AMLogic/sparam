//! Single-ended to mixed-mode (differential and common) transform of a 4-port
//! (Bockelman and Eisenstadt).
//!
//! # Pairing and polarity
//!
//! The caller names two [`PortPair`]s of 0-based ports. Pair 0 is mixed-mode
//! port 1 (for example the input) and pair 1 is mixed-mode port 2. Within a
//! pair, `positive` and `negative` fix the sign of the differential quantities:
//!
//! ```text
//! Vd = Vp − Vn         Id = (Ip − In)/2
//! Vc = (Vp + Vn)/2     Ic = Ip + In
//! ```
//!
//! # Mode order
//!
//! Rows and columns of the result are `[d1, d2, c1, c2]`, so its 2×2 blocks are
//!
//! ```text
//! S_mm = [Sdd  Sdc]      Sdc = rows 0..2, columns 2..4 (common in, differential out)
//!        [Scd  Scc]      Scd = rows 2..4, columns 0..2 (differential in, common out)
//! ```
//!
//! # Normalization and references
//!
//! Both ports of a pair must have the same reference `Z0`; the two pairs may
//! differ. The differential mode is then referred to `2·Z0`, the common mode to
//! `Z0/2`, and the power waves of the [`network`](super) module become
//!
//! ```text
//! a_d = (a_p − a_n)/√2     a_c = (a_p + a_n)/√2
//! ```
//!
//! and likewise for `b`: an orthogonal change of basis, `S_mm = M·S·Mᵀ`, which
//! preserves power. Unequal references inside a pair would mix the modes
//! differently for `a` and `b`, so they are rejected with
//! [`NetworkError::PairReference`]; call [`Network::renormalize`] first.
//!
//! # References
//!
//! * D. E. Bockelman and W. R. Eisenstadt, "Combined differential and
//!   common-mode scattering parameters: theory and simulation," *IEEE Trans.
//!   Microw. Theory Techn.*, vol. 43, no. 7, pp. 1530–1539, 1995.

use super::twoport::finite;
use super::{
    validate_matrix, validate_references, ComplexMatrix, ConversionStep, Network, NetworkError,
};

/// Two single-ended ports that form one mixed-mode port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortPair {
    /// 0-based port taken with positive sign in the differential mode.
    pub positive: usize,
    /// 0-based port taken with negative sign in the differential mode.
    pub negative: usize,
}

/// Checks the pairing and returns the references of modes `[d1, d2, c1, c2]`.
fn mode_references(references: &[f64], pairs: [PortPair; 2]) -> Result<[f64; 4], NetworkError> {
    let mut used = [false; 4];
    for port in pairs.iter().flat_map(|p| [p.positive, p.negative]) {
        match used.get_mut(port) {
            None => {
                return Err(NetworkError::PortIndex {
                    port,
                    port_count: 4,
                })
            }
            Some(true) => return Err(NetworkError::DuplicatePort { port }),
            Some(used) => *used = true,
        }
    }
    for (pair, ports) in pairs.iter().enumerate() {
        let (positive, negative) = (references[ports.positive], references[ports.negative]);
        if positive != negative {
            return Err(NetworkError::PairReference {
                pair,
                positive,
                negative,
            });
        }
    }
    let [first, second] = pairs.map(|p| references[p.positive]);
    let modes = [2.0 * first, 2.0 * second, 0.5 * first, 0.5 * second];
    // Extreme single-ended references can leave the positive finite range.
    validate_references(&modes, 4)?;
    Ok(modes)
}

/// Transforms one 4-port scattering matrix with per-port `references` to mode
/// order `[d1, d2, c1, c2]`; the modes are referred to `[2·Z1, 2·Z2, Z1/2,
/// Z2/2]`, where `Zk` is the reference of pair `k`. See the
/// [module documentation](self).
pub fn mixed_mode_s(
    scattering: &ComplexMatrix,
    references: &[f64],
    pairs: [PortPair; 2],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    if ports != 4 {
        return Err(NetworkError::PortCount {
            expected: 4,
            actual: ports,
        });
    }
    validate_references(references, ports)?;
    mode_references(references, pairs)?;
    // Each mode is (positive ∓ negative)/√2; the two factors of √2 make ½.
    let modes = [(0, -1.0), (1, -1.0), (0, 1.0), (1, 1.0)]
        .map(|(pair, sign)| [(pairs[pair].positive, 1.0), (pairs[pair].negative, sign)]);
    let result = ComplexMatrix::from_fn(4, 4, |row, column| {
        modes[row]
            .iter()
            .flat_map(|&(i, a)| {
                modes[column]
                    .iter()
                    .map(move |&(j, b)| scattering[(i, j)] * (0.5 * a * b))
            })
            .sum()
    });
    finite(result, ConversionStep::MixedMode)
}

impl Network {
    /// The mixed-mode description of a 4-port, as a network whose ports are the
    /// modes `[d1, d2, c1, c2]` and whose references are `[2·Z1, 2·Z2, Z1/2,
    /// Z2/2]`. See the [module documentation](self).
    pub fn to_mixed_mode(&self, pairs: [PortPair; 2]) -> Result<Network, NetworkError> {
        if self.port_count() != 4 {
            return Err(NetworkError::PortCount {
                expected: 4,
                actual: self.port_count(),
            });
        }
        let references = mode_references(&self.references, pairs)?;
        let samples = self.samples.convert(|scattering, sample| {
            mixed_mode_s(scattering, &self.references, pairs)
                .map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: references.to_vec(),
        })
    }
}
