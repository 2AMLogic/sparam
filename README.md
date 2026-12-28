# sparam

A from-scratch, MIT-licensed Rust library and CLI for N-port Touchstone (`.sNp`) S-parameter networks — network conversions, passivity/causality/stability verification, spiral-inductor figure extraction, and passivity-enforced SPICE macromodel synthesis.

**Status: seed skeleton only.** This repository holds the plan, the clean-room
MIT licence boundary, and the Cargo workspace skeleton.

## Why build this

Electromagnetic solvers ([fasterhenry](https://github.com/2AMLogic/fasterhenry), [geode-fem](https://github.com/2AMLogic/geode-fem), openEMS) produce frequency-domain impedance or scattering matrices, while RF and high-speed mixed-signal circuits require guaranteed-passive, time-domain-stable SPICE subcircuits for transient simulation in [capsaicin](https://github.com/2AMLogic/capsaicin) and ngspice. `sparam` provides one clean-room MIT Rust bridge from `.sNp` tables to verified passive RLCK macromodels and structured JSON RF metrics.

## The plan

1. **Licence gate and Touchstone v1.1 / v2.0 (`.s1p`–`.sNp`) parser/writer.** Lossless RI/MA/DB and Hz/kHz/MHz/GHz handling with per-port reference impedances `Z0`, differentially verified against `scikit-rf`.
2. **N-port network algebra and cascade operations.** Exact S/Y/Z/ABCD/T matrix conversions, port renormalization, de-embedding, series/parallel/cascade composition, pairwise port connections, and mixed-mode differential/common-mode (`Sdd`, `Scc`, `Sdc`) transforms.
3. **Physicality and RF figure-of-merit JSON analyzer.** Singular-value (`sigma_max(S) <= 1`) and Hamiltonian passivity scan, reciprocity symmetry, Kramers-Kronig causality residual, Rollett `K`/`mu` stability, and inductor/transformer `L(f)`, `Q(f)`, `SRF`, and `k(f)` extraction.
4. **Gustavsen-Semlyen rational vector fitting.** Pole relocation, real/complex conjugate pole-residue identification, and residue perturbation passivity enforcement.
5. **Equivalent passive SPICE subcircuit emission.** Synthesize standard SPICE RLC / Foster / Cauer netlists matching fitted `Y(s)`/`Z(s)` across frequency and verified stable in `ngspice` and `capsaicin` AC + transient runs.

## Correctness

Every module is tested against analytical / synthetic cases with known exact
answers and differentially checked against `scikit-rf` (BSD-3-Clause) and `ngspice` AC/transient sweeps run as external black-box oracles — sharing zero
oracle source code.

### The `scikit-rf` check

[`sparam/tests/scikit_rf_oracle.rs`](sparam/tests/scikit_rf_oracle.rs) runs
`scikit-rf` 2.3.0 as a separate process and compares the S/Z/Y conversions,
reference renormalization (1 to 4 ports, real references), four-port network
connections and the rational admittance fit with it. CI requires it on
`ubuntu-24.04`. With Python 3.12 or
later, from the repository root:

```sh
python3 -m venv target/oracle-venv
target/oracle-venv/bin/python -m pip install -r sparam/tests/oracle/requirements.txt
SPARAM_REQUIRE_SKRF=1 SPARAM_ORACLE_PYTHON="$PWD/target/oracle-venv/bin/python" \
    cargo test -p sparam --test scikit_rf_oracle
```

Without `SPARAM_REQUIRE_SKRF=1` these tests pass when `scikit-rf` is not
available and print `SKIPPED` on stderr.

### The SPICE subcircuit check

`sparam::spice::emit_subcircuit` writes a verified passive admittance model as
a `.SUBCKT` of `R`, `C` and `G` elements; the module documentation states the
supported models, the pin order and the realization.
[`sparam/tests/spice_synthesis.rs`](sparam/tests/spice_synthesis.rs) solves the
emitted text by nodal analysis, and runs AC and terminated-step decks in
`ngspice` when it is installed. The terminations, time windows, bounds and
tolerances are in the header of that file.

```sh
SPARAM_REQUIRE_NGSPICE=1 cargo test -p sparam --test spice_synthesis
```

`SPARAM_NGSPICE` names another `ngspice` executable. Without
`SPARAM_REQUIRE_NGSPICE` the run is skipped with a `SKIPPED` message when
`ngspice` is missing; CI does not install it. `capsaicin` does not simulate
decks yet. `SPARAM_CAPSAICIN` is a hook for when it does: it names an
executable that accepts `-b -r <raw> <deck>` and writes an ASCII raw file, and
it gets the same decks and checks.

## Licence

MIT. See [`LICENSE`](LICENSE) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
