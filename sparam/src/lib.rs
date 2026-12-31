//! `sparam` — clean-room MIT Rust Touchstone (`.snp`) S-parameter toolkit, passivity/causality checker, and passive SPICE macromodel synthesizer.
//!
//! [`network`] holds the N-port network model and its S, Z and Y conversions.
//! [`touchstone`] reads and writes Touchstone 1.x and 2.0 files. [`vecfit`] fits
//! rational admittance macromodels, which [`passivity`] verifies at every
//! frequency and, when they violate, repairs by perturbing their residues;
//! [`causality`] reports the Kramers-Kronig residual of sampled data and
//! [`spice`] emits a verified passive model as a SPICE subcircuit.
//! [`vecfit`] also fits rational scattering models directly from `S`.
//! [`passivity::verify_scattering_passivity`] checks their power-wave gain
//! from DC to infinity, and [`passivity::enforce_scattering_passivity`] repairs them.
//! [`time_domain`] gives phase, group delay and time-domain responses.
//! [`trl`] removes distributed two-port fixtures using thru-reflect-line standards.
//!
//! [`adaptive`] chooses the frequencies an expensive solver is run at and
//! interpolates between them.
//!
//! [`checks`] tests sampled data for passivity and reciprocity and computes
//! two-port stability and gain figures. [`passives`] extracts inductor and
//! transformer figures and Π-model branches. The `sparam` binary reports the
//! checks, inductor and transformer figures and Π model as JSON, and its `fit`
//! command writes a passive SPICE subcircuit fitted to a Touchstone file with a
//! JSON report of its error against the samples.

pub mod adaptive;
pub mod causality;
pub mod checks;
pub mod network;
pub mod passives;
pub mod passivity;
pub mod spice;
mod svd;
pub mod time_domain;
pub mod touchstone;
pub mod trl;
pub mod vecfit;

/// Positions of the values in ascending [`f64::total_cmp`] order; equal values
/// keep their input order.
fn sorted_positions(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order
}

#[cfg(test)]
mod tests {
    use super::sorted_positions;

    #[test]
    fn sorted_positions_keeps_ties_in_order_and_splits_signed_zeros() {
        let values = [2.0, 0.0, -1.0, 2.0, -0.0, 0.0, -0.0];
        assert_eq!(sorted_positions(&values), [2, 4, 6, 1, 5, 0, 3]);
    }
}
