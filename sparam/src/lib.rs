//! `sparam` — clean-room MIT Rust Touchstone (`.snp`) S-parameter toolkit, passivity/causality checker, and passive SPICE macromodel synthesizer.
//!
//! [`network`] holds the N-port network model and its S, Z and Y conversions;
//! [`vecfit`] its rational admittance macromodels by vector fitting;
//! [`touchstone`] reads and writes Touchstone 1.x files. The RF figure
//! extraction and the macromodel synthesis follow the workspace plan in the
//! repository README.

pub mod network;
pub mod touchstone;
pub mod vecfit;
