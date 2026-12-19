# sparam

A from-scratch, MIT-licensed Rust library and CLI for N-port Touchstone (`.sNp`) S-parameter networks — network conversions, passivity/causality/stability verification, spiral-inductor figure extraction, and passivity-enforced SPICE macromodel synthesis.

**Status: seed skeleton only.** This repository holds the plan, the clean-room
MIT licence boundary, and the Cargo workspace skeleton.

## Why build this

Electromagnetic solvers ([fasterhenry](https://github.com/2AMLogic/fasterhenry), [geode-fem](https://github.com/2AMLogic/geode-fem), openEMS) produce frequency-domain impedance or scattering matrices, while RF and high-speed mixed-signal circuits require guaranteed-passive, time-domain-stable SPICE subcircuits for transient simulation in [capsaicin](https://github.com/2AMLogic/capsaicin) and ngspice. `sparam` provides one clean-room MIT Rust bridge from `.sNp` tables to verified passive RLCK macromodels and structured JSON RF metrics.

## The plan

1. **Licence gate and Touchstone v1.1 / v2.0 (`.s1p`–`.sNp`) parser/writer.** Lossless RI/MA/DB and Hz/kHz/MHz/GHz handling with per-port reference impedances `Z0`, differentially verified against `scikit-rf`.
2. **N-port network algebra and cascade operations.** Exact S/Y/Z/ABCD/T matrix conversions, port renormalization, de-embedding, series/parallel/cascade composition, and mixed-mode differential/common-mode (`Sdd`, `Scc`, `Sdc`) transforms.
3. **Physicality and RF figure-of-merit JSON analyzer.** Singular-value (`sigma_max(S) <= 1`) and Hamiltonian passivity scan, reciprocity symmetry, Kramers-Kronig causality residual, Rollett `K`/`mu` stability, and inductor/transformer `L(f)`, `Q(f)`, `SRF`, and `k(f)` extraction.
4. **Gustavsen-Semlyen rational vector fitting.** Pole relocation, real/complex conjugate pole-residue identification, and residue perturbation passivity enforcement.
5. **Equivalent passive SPICE subcircuit emission.** Synthesize standard SPICE RLC / Foster / Cauer netlists matching fitted `Y(s)`/`Z(s)` across frequency and verified stable in `ngspice` and `capsaicin` AC + transient runs.

## Correctness

Every module is tested against analytical / synthetic cases with known exact
answers and differentially checked against `scikit-rf` (BSD-3-Clause) and `ngspice` AC/transient sweeps run as external black-box oracles — sharing zero
oracle source code.

## Licence

MIT. See [`LICENSE`](LICENSE) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
