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
//! from DC to infinity.
//! [`time_domain`] gives phase, group delay and time-domain responses.
//! [`trl`] removes distributed two-port fixtures using thru-reflect-line standards.
//! RF figure extraction follows the workspace plan in the repository README.

pub mod causality;
pub mod network;
pub mod passivity;
pub mod spice;
mod svd;
pub mod time_domain;
pub mod touchstone;
pub mod trl;
pub mod vecfit;
