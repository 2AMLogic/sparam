//! Transform between single-ended and mixed-mode (differential and common)
//! scattering matrices (Bockelman and Eisenstadt; Ferrero and Pirola for any
//! number of ports).
//!
//! # Pairing and polarity
//!
//! The caller names [`PortPair`]s of 0-based ports. Pair `k` becomes mixed-mode
//! port `k` (for example one end of one differential lane). Within a pair,
//! `positive` and `negative` fix the sign of the differential quantities:
//!
//! ```text
//! Vd = Vp − Vn         Id = (Ip − In)/2
//! Vc = (Vp + Vn)/2     Ic = Ip + In
//! ```
//!
//! [`mixed_mode_s`] and [`Network::to_mixed_mode`] take a 4-port and two pairs.
//! [`mixed_mode_n_s`] and [`Network::to_mixed_mode_n`] take a network of any
//! size, any number of pairs and a list of the ports that stay single-ended.
//! Every port must appear exactly once across the two lists: none is implied.
//! Zero pairs is allowed, and then only reorders the ports.
//! [`single_ended_s`] and [`Network::to_single_ended`] are the inverses; they
//! take the same two lists, which name *single-ended* port numbers.
//!
//! # Mode order
//!
//! With `P` pairs and `K` single-ended ports, rows and columns of the
//! mixed-mode matrix are
//!
//! ```text
//! [d1, …, dP, c1, …, cP, s1, …, sK]
//! ```
//!
//! The differential and common modes follow the order of `pairs`, and the
//! single-ended ports follow the order of the `single_ended` list (not their
//! port numbers). For two pairs on a 4-port this is `[d1, d2, c1, c2]`, so its
//! 2×2 blocks are
//!
//! ```text
//! S_mm = [Sdd  Sdc]      Sdc = rows 0..2, columns 2..4 (common in, differential out)
//!        [Scd  Scc]      Scd = rows 2..4, columns 0..2 (differential in, common out)
//! ```
//!
//! # Normalization and references
//!
//! Both ports of a pair must have the same reference `Z0`; pairs and
//! single-ended ports may differ from each other. The differential mode is then
//! referred to `2·Z0`, the common mode to `Z0/2`, a single-ended port keeps its
//! own reference, and the power waves of the [`network`](super) module become
//!
//! ```text
//! a_d = (a_p − a_n)/√2     a_c = (a_p + a_n)/√2
//! ```
//!
//! and likewise for `b`: an orthogonal change of basis, `S_mm = M·S·Mᵀ`, which
//! preserves power. Its inverse is `S = Mᵀ·S_mm·M`. Unequal references inside
//! a pair would mix the modes differently for `a` and `b`, so they are rejected
//! with [`NetworkError::PairReference`]; call [`Network::renormalize`] first.
//!
//! The inverse therefore only accepts, for each pair, a differential reference
//! `Zd` and common reference `Zc` with `Zd = 4·Zc`, to a relative error of
//! 16 machine epsilons, and gives both ports of the pair `Zd/2`. Anything else
//! is [`NetworkError::ModeReference`]; it is not renormalized implicitly. Call
//! [`Network::renormalize`] on the mixed-mode network to change its references
//! first.
//!
//! The forward transform holds its own output to the same ratio. A subnormal
//! pair reference whose half is not representable that closely is also a
//! [`NetworkError::ModeReference`].
//!
//! # References
//!
//! * D. E. Bockelman and W. R. Eisenstadt, "Combined differential and
//!   common-mode scattering parameters: theory and simulation," *IEEE Trans.
//!   Microw. Theory Techn.*, vol. 43, no. 7, pp. 1530–1539, 1995.
//! * A. Ferrero and M. Pirola, "Generalized mixed-mode S-parameters," *IEEE
//!   Trans. Microw. Theory Techn.*, vol. 54, no. 1, pp. 458–463, 2006.

use std::f64::consts::FRAC_1_SQRT_2;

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

/// Checks that `pairs` and `single_ended` name each of `port_count` ports
/// exactly once.
fn validate_assignment(
    port_count: usize,
    pairs: &[PortPair],
    single_ended: &[usize],
) -> Result<(), NetworkError> {
    let mut used = vec![false; port_count];
    let listed = pairs
        .iter()
        .flat_map(|p| [p.positive, p.negative])
        .chain(single_ended.iter().copied());
    for port in listed {
        match used.get_mut(port) {
            None => return Err(NetworkError::PortIndex { port, port_count }),
            Some(true) => return Err(NetworkError::DuplicatePort { port }),
            Some(used) => *used = true,
        }
    }
    match used.iter().position(|&used| !used) {
        Some(port) => Err(NetworkError::UnassignedPort { port }),
        None => Ok(()),
    }
}

/// Checks that `differential` is 4 × `common`, to a relative error of 16
/// machine epsilons. The quotient is formed from the references as they are:
/// scaling either one first can round a subnormal and hide a mismatch.
fn check_mode_ratio(pair: usize, differential: f64, common: f64) -> Result<(), NetworkError> {
    if (differential / common - 4.0).abs() <= 4.0 * 16.0 * f64::EPSILON {
        Ok(())
    } else {
        Err(NetworkError::ModeReference {
            pair,
            differential,
            common,
        })
    }
}

/// Checks the assignment and the single-ended `references`, and returns the
/// references of modes `[d…, c…, s…]`.
fn mode_references(
    references: &[f64],
    pairs: &[PortPair],
    single_ended: &[usize],
) -> Result<Vec<f64>, NetworkError> {
    validate_assignment(references.len(), pairs, single_ended)?;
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
    let paired = |scale: f64| pairs.iter().map(move |p| scale * references[p.positive]);
    let modes: Vec<_> = paired(2.0)
        .chain(paired(0.5))
        .chain(single_ended.iter().map(|&port| references[port]))
        .collect();
    // Extreme single-ended references can leave the positive finite range.
    validate_references(&modes, references.len())?;
    // Halving a subnormal reference can round, which breaks the 4:1 ratio.
    for pair in 0..pairs.len() {
        check_mode_ratio(pair, modes[pair], modes[pairs.len() + pair])?;
    }
    Ok(modes)
}

/// Checks the assignment and the mode references `[d…, c…, s…]`, and returns
/// the single-ended references in port order.
fn single_ended_references(
    modes: &[f64],
    pairs: &[PortPair],
    single_ended: &[usize],
) -> Result<Vec<f64>, NetworkError> {
    validate_assignment(modes.len(), pairs, single_ended)?;
    let mut references = vec![0.0; modes.len()];
    for (pair, ports) in pairs.iter().enumerate() {
        let (differential, common) = (modes[pair], modes[pairs.len() + pair]);
        check_mode_ratio(pair, differential, common)?;
        let reference = 0.5 * differential;
        references[ports.positive] = reference;
        references[ports.negative] = reference;
    }
    for (&port, &reference) in single_ended.iter().zip(&modes[2 * pairs.len()..]) {
        references[port] = reference;
    }
    validate_references(&references, modes.len())?;
    Ok(references)
}

/// One row of the orthogonal matrix `M` or `Mᵀ`: the source indices and signs
/// that make up one destination index. Two terms carry a factor `1/√2`.
type Row = Vec<(usize, f64)>;

/// The rows of `M` (modes from ports).
fn mode_rows(pairs: &[PortPair], single_ended: &[usize]) -> Vec<Row> {
    let mode = |sign: f64| {
        pairs
            .iter()
            .map(move |p| vec![(p.positive, 1.0), (p.negative, sign)])
    };
    mode(-1.0)
        .chain(mode(1.0))
        .chain(single_ended.iter().map(|&port| vec![(port, 1.0)]))
        .collect()
}

/// The rows of `Mᵀ` (ports from modes).
fn port_rows(pairs: &[PortPair], single_ended: &[usize]) -> Vec<Row> {
    let paired = pairs.len();
    let mut ports = vec![Row::new(); 2 * paired + single_ended.len()];
    for (k, pair) in pairs.iter().enumerate() {
        ports[pair.positive] = vec![(k, 1.0), (paired + k, 1.0)];
        ports[pair.negative] = vec![(k, -1.0), (paired + k, 1.0)];
    }
    for (k, &port) in single_ended.iter().enumerate() {
        ports[port] = vec![(2 * paired + k, 1.0)];
    }
    ports
}

/// `T·S·Tᵀ` for the orthogonal `T` described by `rows`.
fn change_basis(matrix: &ComplexMatrix, rows: &[Row]) -> Result<ComplexMatrix, NetworkError> {
    let result = ComplexMatrix::from_fn(rows.len(), rows.len(), |row, column| {
        let (row, column) = (&rows[row], &rows[column]);
        // Two factors of 1/√2 are taken as an exact ½.
        let scale = match (row.len(), column.len()) {
            (2, 2) => 0.5,
            (1, 1) => 1.0,
            _ => FRAC_1_SQRT_2,
        };
        row.iter()
            .flat_map(|&(i, a)| {
                column
                    .iter()
                    .map(move |&(j, b)| matrix[(i, j)] * (scale * a * b))
            })
            .sum()
    });
    finite(result, ConversionStep::MixedMode)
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
    mixed_mode_n_s(scattering, references, &pairs, &[]).map(|(matrix, _)| matrix)
}

/// Transforms one scattering matrix of any size with per-port `references` to
/// mode order `[d1…dP, c1…cP, s1…sK]`, and returns it with the references of
/// those modes. `pairs` and `single_ended` must name every port exactly once.
/// See the [module documentation](self).
pub fn mixed_mode_n_s(
    scattering: &ComplexMatrix,
    references: &[f64],
    pairs: &[PortPair],
    single_ended: &[usize],
) -> Result<(ComplexMatrix, Vec<f64>), NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    let modes = mode_references(references, pairs, single_ended)?;
    let matrix = change_basis(scattering, &mode_rows(pairs, single_ended))?;
    Ok((matrix, modes))
}

/// The inverse of [`mixed_mode_n_s`]: takes a matrix in mode order
/// `[d1…dP, c1…cP, s1…sK]` with its `mode_references`, and returns the
/// single-ended matrix and references in port order. `pairs` and
/// `single_ended` are the lists of the forward transform.
///
/// Each pair needs a differential reference of 4 × its common reference, else
/// the error is [`NetworkError::ModeReference`]. The `port` of a
/// [`NetworkError::ReferenceValue`] or [`NetworkError::ReferenceCount`] error
/// refers to `mode_references`. See the [module documentation](self).
pub fn single_ended_s(
    mixed: &ComplexMatrix,
    mode_references: &[f64],
    pairs: &[PortPair],
    single_ended: &[usize],
) -> Result<(ComplexMatrix, Vec<f64>), NetworkError> {
    let ports = validate_matrix(mixed)?;
    validate_references(mode_references, ports)?;
    let references = single_ended_references(mode_references, pairs, single_ended)?;
    let matrix = change_basis(mixed, &port_rows(pairs, single_ended))?;
    Ok((matrix, references))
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
        self.to_mixed_mode_n(&pairs, &[])
    }

    /// The mixed-mode description of a network of any size, with ports
    /// `[d1…dP, c1…cP, s1…sK]`. `pairs` and `single_ended` must name every port
    /// exactly once. See the [module documentation](self).
    pub fn to_mixed_mode_n(
        &self,
        pairs: &[PortPair],
        single_ended: &[usize],
    ) -> Result<Network, NetworkError> {
        let references = mode_references(&self.references, pairs, single_ended)?;
        let rows = mode_rows(pairs, single_ended);
        let samples = self.samples.convert(|scattering, sample| {
            change_basis(scattering, &rows).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references,
        })
    }

    /// The inverse of [`Network::to_mixed_mode_n`]: reads this network's ports
    /// as modes `[d1…dP, c1…cP, s1…sK]` and returns the single-ended network.
    /// `pairs` and `single_ended` are the lists of the forward transform. Each
    /// pair needs a differential reference of 4 × its common reference. See the
    /// [module documentation](self).
    pub fn to_single_ended(
        &self,
        pairs: &[PortPair],
        single_ended: &[usize],
    ) -> Result<Network, NetworkError> {
        let references = single_ended_references(&self.references, pairs, single_ended)?;
        let rows = port_rows(pairs, single_ended);
        let samples = self.samples.convert(|mixed, sample| {
            change_basis(mixed, &rows).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references,
        })
    }
}
