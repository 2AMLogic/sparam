//! `sparam` — clean-room MIT Rust Touchstone (`.snp`) S-parameter toolkit, passivity/causality checker, and passive SPICE macromodel synthesizer.
//!
//! [`network`] holds the N-port network model and its S, Z and Y conversions.
//! [`touchstone`] reads and writes Touchstone 1.x files. [`vecfit`] fits
//! rational admittance macromodels, which [`passivity`] verifies at every
//! frequency. RF figure extraction and macromodel synthesis follow the
//! workspace plan in the repository README.

pub mod network;
pub mod passivity;
pub mod touchstone;
pub mod vecfit;
