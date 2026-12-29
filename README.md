# sparam

A from-scratch, MIT-licensed Rust library and command-line tool for N-port
Touchstone (`.sNp`) S-parameter networks.

**Status: early library, not released.** You can read and write Touchstone 1.x
files, convert and combine networks, fit and verify rational scattering and
admittance models, emit verified passive models of either kind as SPICE
subcircuits, check sampled data for passivity, reciprocity and causality, and
report two-port stability, inductor and transformer figures and Π-model branches as
JSON. `sparam fit` turns a Touchstone file into a passive SPICE subcircuit.

## Status

### What works

The modules are library API of the [`sparam`](sparam/src/lib.rs) crate; the
[command line](#command-line) reports the `checks` and `passives` results and
runs the `deembed` and `fit` commands.

| Module | Provides |
|---|---|
| `network` | S/Y/Z conversions, reference renormalization and pairwise port connections for N ports |
| `network::twoport` | ABCD and T parameters; two-port cascade, series and parallel connection |
| `network::noise` | Two-port noise correlation matrices, noise figure and circles, noisy cascade, series and parallel composition, passive thermal noise |
| `network::resample` | Linear frequency resampling and a shared frequency axis for two networks |
| `network::termination` | Port termination and reduction |
| `network::mixed_mode` | Differential and common modes of a four-port |
| `touchstone` | Touchstone 1.x read and write, including two-port noise data |
| `vecfit` | Stable rational fits of reciprocal admittance models and reciprocal or non-reciprocal scattering models |
| `passivity` | Continuous-frequency passivity verification and repair of fitted admittance and scattering models |
| `causality` | Kramers-Kronig residual of sampled data |
| `trl` | Two-port thru-reflect-line and multiline calibration, fixture de-embedding and line propagation constant |
| `deembed` | Open, short, open-short and short-open de-embedding of lumped two-port fixtures |
| `time_domain` | Unwrapped phase, group delay, windowed impulse and step responses, reflection TDR impedance |
| `spice` | SPICE subcircuits from verified passive admittance and scattering models |
| `checks` | Passivity and reciprocity of sampled data; two-port `K`, `mu`, `mu'`, `\|Delta\|`, MSG, MAG and Mason's `U` |
| `passives` | Inductor `L(f)`, `R(f)`, `Q(f)`, `Q_max` and self-resonant frequency, single-ended or differential; two-port Π-model series `L`, `R` and shunt `C`, `G`; two-winding transformer `L_1`, `L_2`, `R_1`, `R_2`, `M`, `k`, `n`, `Q_1`, `Q_2` and `G_max` |

### Command line

```sh
cargo run -p sparam -- check amplifier.s2p
cargo run -p sparam -- inductor spiral.s2p --mode diff
cargo run -p sparam -- pi spiral.s2p
cargo run -p sparam -- transformer coupled.s2p
cargo run -p sparam -- deembed --method open-short --dut meas.s2p \
    --open open.s2p --short short.s2p -o dut.s2p --json report.json
cargo run -p sparam -- fit spiral.s2p -o spiral.sp --report spiral.json
```

`check` reports passivity, reciprocity and, for a two-port, stability and gain.
`inductor` and `transformer` report the passive-component figures with the same
passivity and reciprocity summaries; `transformer` takes a two-port with the
primary on port 1 and the secondary on port 2.
`pi` splits a two-port into the series `L_s`, `R_s` and shunt `C_p`, `G_p` of a
Π model at every frequency, with port and differential `Q` and self-resonance,
the `Y12`/`Y21` reciprocity residual and a warning for each shunt too small to
separate from the series branch. The output is deterministic JSON
(`schema_version` 1), and its lists are bounded by `--max-violations` (default
20) and `--max-points` (default 1000), each marked `truncated` when cut.
Tolerances default to `1e-8` for passivity and `1e-6` for reciprocity.
`--strict` exits with status 1 when
passivity or reciprocity fails; `--strict=passivity` or `--strict=reciprocity`
selects one. Unreadable input exits with status 2. `sparam --help` lists the
options; the [`checks`](sparam/src/checks.rs) and
[`passives`](sparam/src/passives.rs) module documentation states the formulas
and how undefined values are reported; the latter also gives the Π-model
conditioning metric, Q terminations and resonance convention.

`deembed` removes lumped pad and lead parasitics from a measured two-port.
With `Y` in siemens and `Z` in ohms, and `m`, `o`, `s` the measurement, open and
short:

| `--method` | Standards | Fixture assumed, from the probes to the DUT | Corrected DUT |
|---|---|---|---|
| `open` | `--open` | shunt | `Y = Ym − Yo` |
| `short` | `--short` | series | `Z = Zm − Zs` |
| `open-short` | both | shunt, then series | `Z = (Ym − Yo)⁻¹ − (Ys − Yo)⁻¹` |
| `short-open` | both | series, then shunt | `Y = (Zm − Zs)⁻¹ − (Zo − Zs)⁻¹` |

The open standard leaves the DUT plane empty; the short shorts both DUT
terminals to ground. All inputs are two-ports on exactly the same frequencies,
each with its own real positive per-port references. The `-o` file is
Touchstone 1.x, so its name must end in `.s2p` (case-insensitive). The output has the
references of `--dut` and no noise data; noise is not de-embedded. The optional
`--json` report holds `schema_version` (1), `command` (`deembed`), `method`,
`ports` and `samples`. A missing or unused standard, an unreadable file, a
singular correction, another `-o` extension, or `-o` and `--json` paths that
reach one file (including through links) exits with status 2.

Output files are staged beside their destinations and renamed into place, so a
failed write leaves the previous files as they were. This needs a writable
output directory, and another name hard-linked to an output keeps the old
contents. A symbolic link is followed. A reader of an output path sees the
previous file or the complete new one. Devices, pipes and inherited descriptors
such as `/dev/stdout` are written directly; a redirected descriptor keeps its
offset and append mode.
Concurrent `fit` and `deembed` runs can write different files in one directory.
While either command holds a regular output name for publication, another
writer to that name exits with status 2. A killed run can leave its private
staging directory, `.sparam-publish.<filename>`, beside the output
(`.sparam-publish-long.<hash>` for a very long filename). Recover any backup
named `old` before removing that directory to release the name.
The [`deembed`](sparam/src/deembed.rs) module documentation states the limits.

`fit` reads the file with its per-port references, fits a reciprocal admittance
model, enforces passivity and writes a `.SUBCKT` (pins `p1` … `pN` `ref`) and a
JSON report with its own `schema_version` 1: the fit order, references,
passivity verdict, enforcement iterations, and the RMS and maximum error of the
emitted circuit in linear S, dB and degrees. The order is searched
deterministically, or set with `--real-poles` and `--pole-pairs`. Both files are
written only if the RMS `|S_model - S_sample|` is at most 0.01; otherwise the
command exits nonzero and leaves both paths as they were. The
[`fit` module documentation](sparam/src/bin/sparam/fit.rs) defines the search
and the metrics. The input must have an admittance matrix at every sample and be
reciprocal. Data that needs a negative direct or proportional term, or a
negative capacitor, is refused.

The library's sampled passivity and reciprocity reports retain the first 20
violating intervals and samples, respectively. `passivity_with_limit` and
`reciprocity_with_limit` accept a different limit, including zero. Counts and
worst samples cover the full sweep. Inductor extraction requires strictly
increasing sample frequencies for resonance interpolation. Transformer
extraction takes a two-port; four-port data is reduced to the differential
two-port of its windings with `Network::to_mixed_mode` and `Network::terminate`
first, as the `passives` module documentation shows.

### What does not work yet

- The command line has no causality report, and its sampled checks say nothing
  about frequencies between samples.

### Limits you may meet first

- The reader rejects Touchstone 2.0 keywords (#8), H and G parameters, and Y or
  Z data with unequal per-port references.
- Reference impedances are real and positive.
- Cascade, series and parallel composition take two-ports only. Operations
  combining two networks need exactly the same frequency list. Use
  `Network::common_axis` and `Network::resample` to align different sweeps.
- TRL returns the DUT at the fixture ends with the line's real characteristic
  impedance. Its reflect and line phase estimates resolve sign and phase
  ambiguities. At each frequency at least one line must have a phase delay
  distinct from the thru modulo 180°.
- Mixed-mode conversion takes a four-port with exactly two port pairs (#49).
- Impulse, step and TDR responses need a uniform grid from DC, or a gap below
  it of a whole number of steps and an explicit request to extrapolate. The TDR
  profile does not de-embed multiple reflections.
- The admittance fit (`fit_admittance`, `fit_scattering`) needs an admittance
  matrix at every sample and reciprocal data. `fit_scattering_direct` fits `S`
  itself and needs neither.
- `passivity::verify_scattering_passivity(&model)` checks the largest
  power-wave singular value from DC through infinity, including between fit
  samples and outside the measured band. `Passive` accepts gain up to
  `1 + 1e-9`. `Violating` records a gain witness and reports frequency bands
  in hertz. An absent upper edge means the band extends to infinity. Check
  `bands_complete` before treating the list as exhaustive. An unstable,
  oversized or numerically inconclusive model has no passive verdict.
- `passivity::enforce_scattering_passivity(&model, frequencies_hz, max_iterations)`
  repairs a violating scattering fit by scaling all residues and the direct
  term together. A strong violation can attenuate every port and band. The
  result preserves poles and port references and reports the Frobenius norms
  of the stacked residue changes and the direct-term change, plus the largest
  Frobenius response change on the supplied frequencies. An empty frequency
  slice skips that measurement. Each update requires continuous verification.
  The cap is 1 to 64 updates and the verifier's pencil order limit is 600.
- The [SPICE emitters](#the-spice-subcircuit-check) verify passivity before
  writing an admittance or scattering model as a subcircuit.
- Passivity verification and repair have size and conditioning limits: see
  `MAX_STATES`, `MAX_POLE_SPREAD` and `MAX_WORKING_SET_BYTES`.
- There is no release. The workspace version is `0.0.0`, so depend on the Git
  repository. The minimum Rust version is 1.90.

## Example

Read a one-port Touchstone file, print its input impedance, and rewrite it for a
75 Ω reference. From the [`sparam`](sparam) crate directory, run
`cargo run --example read_touchstone`. CI checks that this block matches
[`examples/read_touchstone.rs`](sparam/examples/read_touchstone.rs) and runs
the example.

```rust
use sparam::touchstone::{read_file, write_string, WriteOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = read_file("tests/fixtures/touchstone_v1/load.s1p", None)?;

    let impedance = data.network.to_impedance()?;
    for (hertz, z) in impedance.frequencies().iter().zip(impedance.matrices()) {
        let z = z[(0, 0)];
        println!("{hertz} Hz: {:.3} {:+.3}j ohm", z.re, z.im);
    }

    let renormalized = data.network.renormalize(&[75.0])?;
    let text = write_string(&renormalized.into(), WriteOptions::default())?;
    print!("{text}");
    Ok(())
}
```

## Why build this

Electromagnetic solvers ([fasterhenry](https://github.com/2AMLogic/fasterhenry), [geode-fem](https://github.com/2AMLogic/geode-fem), openEMS) produce frequency-domain impedance or scattering matrices, while RF and high-speed mixed-signal circuits require guaranteed-passive, time-domain-stable SPICE subcircuits for transient simulation in [capsaicin](https://github.com/2AMLogic/capsaicin) and ngspice. The goal of `sparam` is one clean-room MIT Rust bridge from `.sNp` tables to verified passive RLCK macromodels and structured JSON RF metrics.

## The plan

These are the goals of the project, not a list of features. [Status](#status)
says what exists, and [`ROADMAP.md`](ROADMAP.md) what is open.

1. **Licence gate and Touchstone v1.1 / v2.0 (`.s1p`–`.sNp`) parser/writer.** Lossless RI/MA/DB and Hz/kHz/MHz/GHz handling with per-port reference impedances `Z0`, differentially verified against `scikit-rf`.
2. **N-port network algebra and cascade operations.** Exact S/Y/Z/ABCD/T matrix conversions, port renormalization, de-embedding, series/parallel/cascade composition, pairwise port connections, and mixed-mode differential/common-mode (`Sdd`, `Scc`, `Sdc`) transforms.
3. **Physicality and RF figure-of-merit JSON analyzer.** Singular-value (`sigma_max(S) <= 1`) and Hamiltonian passivity scan, reciprocity symmetry, Kramers-Kronig causality residual, Rollett `K`/`mu` stability, and inductor/transformer `L(f)`, `Q(f)`, `SRF`, and `k(f)` extraction.
4. **Gustavsen-Semlyen rational vector fitting.** Pole relocation, real/complex conjugate pole-residue identification, and residue perturbation passivity enforcement.
5. **Equivalent passive SPICE subcircuit emission.** Synthesize standard SPICE RLC / Foster / Cauer netlists matching fitted `Y(s)`/`Z(s)` across frequency and verified stable in `ngspice` and `capsaicin` AC + transient runs.

## Correctness

Modules are tested against analytical and synthetic cases with known answers.
Some are also checked against `scikit-rf` (BSD-3-Clause), run as an external
black-box oracle that shares no source code with `sparam`. SPICE output is also
checked with `ngspice` AC and transient runs, which CI requires on
`ubuntu-24.04` as well (see
[the SPICE subcircuit check](#the-spice-subcircuit-check)).

### The `scikit-rf` check

[`sparam/tests/scikit_rf_oracle.rs`](sparam/tests/scikit_rf_oracle.rs) and
[`sparam/tests/touchstone_skrf.rs`](sparam/tests/touchstone_skrf.rs) run
`scikit-rf` 2.3.0 as a separate process. They compare the S/Z/Y conversions,
reference renormalization (1 to 4 ports, real references), four-port network
connections, linear frequency resampling (3 and 4 ports), group delay,
impulse and step responses, the rational admittance and scattering fits, two-port noise
(renormalization, spot noise figure and cascade) and Touchstone 1.x files.
They also compare de-embedded DUT scattering and line propagation against
`TRL` with a flush thru and `NISTMultilineTRL` with a non-zero thru, and the
four lumped de-embeddings against `Open`, `Short`, `OpenShort` and `ShortOpen`.
CI
requires the checks on `ubuntu-24.04`. With Python 3.12 or later, from the
repository root:

```sh
python3 -m venv target/oracle-venv
target/oracle-venv/bin/python -m pip install -r sparam/tests/oracle/requirements.txt
SPARAM_REQUIRE_SKRF=1 SPARAM_ORACLE_PYTHON="$PWD/target/oracle-venv/bin/python" \
    cargo test -p sparam --test scikit_rf_oracle --test touchstone_skrf
```

Without `SPARAM_REQUIRE_SKRF=1` these tests pass when `scikit-rf` is not
available and print `SKIPPED` on stderr.

### The SPICE subcircuit check

`sparam::spice::emit_subcircuit` takes a rational admittance model and
`sparam::spice::emit_scattering_subcircuit` takes a rational scattering model.
Each verifies passivity before writing `.SUBCKT <name> p1 … pN ref` using
only `R`, `C` and linear `G` elements. The scattering circuit uses the
model's real power waves and per-port references directly, including for an
ideal through, short or open.

[`sparam/tests/spice_synthesis.rs`](sparam/tests/spice_synthesis.rs) solves the
emitted text by nodal analysis, and runs AC and terminated-step decks in
`ngspice` when it is installed. Scattering tests drive each pin in turn
through its reference impedance and terminate the other pins in theirs.
The test header gives the time windows, voltage bounds and tolerances.
[`sparam/tests/transformer.rs`](sparam/tests/transformer.rs) runs one AC deck
the same way: it measures the power transfer of coupled inductors at
simultaneous conjugate match and compares it with the extracted `G_max`.

```sh
SPARAM_REQUIRE_NGSPICE=1 cargo test -p sparam --test spice_synthesis
```

`SPARAM_NGSPICE` names another `ngspice` executable. Without
`SPARAM_REQUIRE_NGSPICE` the run is skipped with a `SKIPPED` message when
`ngspice` is missing. CI installs the `ngspice` package of `ubuntu-24.04` on
that runner, prints its version in the job log and sets
`SPARAM_REQUIRE_NGSPICE=1`; the `ubuntu-24.04-arm` runner has no `ngspice` and
skips. `capsaicin` does not simulate decks yet. `SPARAM_CAPSAICIN` is a hook
for when it does: it names an executable that accepts `-b -r <raw> <deck>` and
writes an ASCII raw file, and it gets the same decks and checks.

## Licence

MIT. See [`LICENSE`](LICENSE) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
