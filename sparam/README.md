# sparam

A from-scratch, MIT-licensed Rust library and command-line tool for N-port
Touchstone (`.sNp`) S-parameter networks: Touchstone 1.x files, network
conversions, rational admittance and scattering fits, continuous-frequency
passivity verification, SPICE subcircuits for verified passive admittance
models, sampled passivity, reciprocity and causality checks, and two-port
stability and inductor figures, and open and short de-embedding. The
`sparam check` and `sparam inductor` commands report JSON, and
`sparam deembed` writes a corrected two-port. Nothing is released.

See the [workspace README](../README.md) for the status, limits, an example and
the plan.
