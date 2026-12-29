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
//! [`deembed`] removes lumped pads and leads using open and short standards.
//!
//! [`checks`] tests sampled data for passivity and reciprocity and computes
//! two-port stability and gain figures. [`passives`] extracts inductor and
//! transformer figures and Π-model branches. The `sparam` binary reports the
//! checks, inductor and transformer figures and Π model as JSON and de-embeds
//! two-port measurements. Its `fit` command writes a passive SPICE subcircuit
//! fitted to a Touchstone file with a JSON report of its error against the
//! samples.

pub mod causality;
pub mod checks;
pub mod deembed;
pub mod network;
pub mod passives;
pub mod passivity;
pub mod spice;
mod svd;
pub mod time_domain;
pub mod touchstone;
pub mod trl;
pub mod vecfit;
