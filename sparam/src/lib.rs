//! `sparam` — clean-room MIT Rust Touchstone (`.snp`) S-parameter toolkit, passivity/causality checker, and passive SPICE macromodel synthesizer.
//!
//! [`network`] holds the N-port network model and its S, Z and Y conversions.
//! [`touchstone`] reads and writes Touchstone 1.x files. [`vecfit`] fits
//! rational admittance macromodels, which [`passivity`] verifies at every
//! frequency and, when they violate, repairs by perturbing their residues;
//! [`causality`] reports the Kramers-Kronig residual of sampled data. RF
//! figure extraction and macromodel synthesis follow the workspace plan in
//! the repository README.

// Compiles and runs the Rust examples of the workspace README under `cargo test`.
#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
struct ReadmeDoctests;

pub mod causality;
pub mod network;
pub mod passivity;
pub mod touchstone;
pub mod vecfit;
