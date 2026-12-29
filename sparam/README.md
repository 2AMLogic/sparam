# sparam

A from-scratch, MIT-licensed Rust library and command-line tool for N-port
Touchstone (`.sNp`) S-parameter networks: Touchstone 1.x files, network
conversions, rational admittance and scattering fits, continuous-frequency
passivity verification, SPICE subcircuits for verified passive admittance and
scattering models, sampled passivity, reciprocity and causality checks, and
two-port stability, inductor and transformer figures and Π-model extraction.
The library also provides open and short de-embedding. The `sparam check`,
`sparam inductor`, `sparam transformer` and `sparam pi` commands report JSON.
`sparam deembed` writes a corrected two-port. `sparam fit <in.sNp> -o <out.sp>
--report <fit.json>` writes a passive SPICE subcircuit fitted to the file, with
an error report. Nothing is released.

See the [workspace README](../README.md) for the status, limits, an example and
the plan.
