# Roadmap

`sparam` is a from-scratch, MIT-licensed Rust library and CLI for N-port
Touchstone (`.sNp`) S-parameter networks. It is driving toward one bridge from
the frequency-domain tables that electromagnetic solvers produce to passive
SPICE subcircuits that are verified stable in `ngspice` and `capsaicin` AC and
transient runs, with structured JSON RF metrics along the way
([`README.md`](README.md) §Why build this). The deliverable is the five-step
plan in [`README.md`](README.md) §The plan, every module tested against cases
with known exact answers and checked differentially against `scikit-rf` and
`ngspice` run as external black-box oracles.

Status as of 2026-12-21, `main` @ `ab53cc7`. This file orders the work. It is
not the plan itself, which is [`README.md`](README.md) §The plan, nor the rules,
which are in [`CLAUDE.md`](CLAUDE.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
Scope and acceptance criteria of record live in the issues linked below.
`WORK_PLAN.md` is a generated snapshot of tracker labels, not direction.

## Where it stands

The repository is a seed skeleton, as [`README.md`](README.md) says.

Done and on `main`:

- The clean-room licence boundary and the spec route for copyleft sources
  ([`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/specs/README.md`](docs/specs/README.md)).
- The licence gate in CI: permissive-only dependencies through `cargo-deny`
  ([`deny.toml`](deny.toml)), a copyleft-notice scan and spec-route path
  isolation ([`scripts/licence-gate.sh`](scripts/licence-gate.sh)), with a
  self-test ([`scripts/licence-gate-selftest.sh`](scripts/licence-gate-selftest.sh)).
  Landed by #4, hardened by #16, #17 and #21. This is the gate half of plan
  item 1.
- Format, clippy and test jobs on two runners
  ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

Not on `main`:

- Any engine code. [`sparam/src/lib.rs`](sparam/src/lib.rs) is a stub with one
  placeholder test, and the workspace has no dependencies.
- Any specification under `docs/specs/` beyond its README, and `docs/sources.md`.
- Any fixture, benchmark, or `scikit-rf` / `ngspice` oracle run. CI installs
  neither oracle.
- A release. The workspace version is `0.0.0` ([`Cargo.toml`](Cargo.toml)).

## Now

- **N-port network model, S/Y/Z conversions and reference renormalization**
  (#5). Built in PR #20, which is approved and waiting to merge. Every other
  engine issue depends on it, directly or through its successors.

## Next

The tracker's own dependency lines give this order. Each item opens when the
one it names lands.

1. **Touchstone v1.1 reader and writer, including noise data** (#6). Needs #5.
2. **Two-port cascade and composition, port reduction, mixed-mode transforms**
   (#7). Needs #5.
3. **Touchstone v2.0 with per-port references** (#8). Needs #5 and #6.
4. **Declare the workspace `rust-version`** (#25). Needs #5, which brings the
   first dependencies.

Items 1 to 3, with #5, complete #1, which is plan items 1 and 2.

## Later

- **Physicality checks, inductor figures and the `sparam` CLI** (#2): sampled
  passivity, reciprocity, Rollett `K` / `mu` stability, `L(f)`, `Q(f)`, `SRF`,
  and the `check` and `inductor` subcommands. Plan item 3. Needs #1. It also
  provides the CLI binary that #13, #28, #29 and #30 extend.
- **Vector fitting to a passive SPICE subcircuit** (#3), plan items 4 and 5,
  in this order:
  1. Fit stable reciprocal rational admittance models (#9). Needs #5.
  2. Verify continuous-frequency passivity of the fitted model (#10). Needs #9.
  3. Repair passivity violations by residue perturbation (#11). Needs #9, #10.
  4. Emit portable SPICE subcircuits from `R`, `L`, `C`, `G` primitives only
     (#12). Needs #9 and #10.
  5. The `sparam fit` CLI (#13). Needs #2, #8 and #9 to #12.
- **Passive characterization between #2 and #7** (#26): a physical two-port Π
  model for lossy spiral inductors (#28), signed coupling and power-transfer
  figures for two-winding transformers (#29), and open, short, open-short and
  short-open de-embedding (#30). These need #2, #5 and #6; #29 also needs #7.
- **Adaptive rational frequency-sweep sampler** (#27). Proposed, not yet
  approved. Needs #5 and #2.

## Blocked and waiting

- Every open engine issue except #5 carries `loom:blocked` on the open
  predecessors listed above. The chain starts at PR #20.
- #1, #3 and #26 are parent issues, held until all their children land.
- PR #31, a Repo Skills version bump, is approved and held for an operator
  merge decision. The reason is recorded in #14.

## Not planned

Only what the repository already rules out:

- Copying or translating code, comments, grammars, lookup tables, error
  messages or test fixtures from another tool ([`CONTRIBUTING.md`](CONTRIBUTING.md)).
- Reading copyleft sources outside the spec route, or linking them. They run as
  external black-box programs only ([`CONTRIBUTING.md`](CONTRIBUTING.md)).
- Dependencies outside the permissive allowlist ([`deny.toml`](deny.toml)).
- Simulator-specific Laplace or controlled-source extensions in emitted
  subcircuits (#12).
- Complex reference impedances in the network model. #5 scopes positive real
  references only.
- Speed or accuracy claims without the benchmark, hardware, reference version
  and reproducing command ([`CLAUDE.md`](CLAUDE.md)).
- Duplicate ad-hoc interchange schemas where a sibling tool already has one
  ([`CLAUDE.md`](CLAUDE.md) §Siblings first).

## Open direction questions

1. Plan item 3 lists a Kramers-Kronig causality residual, and #2 does not include it. Is causality checking still in scope, and should it be added to #2 or filed as its own issue?
2. Plan item 5 names Foster and Cauer netlists matching fitted `Y(s)`/`Z(s)`, while #9 to #12 cover admittance models only. Are impedance-form fitting and Cauer synthesis wanted, or should the README plan be narrowed to what #3 delivers?
3. The README says every module is differentially checked against `scikit-rf` and `ngspice`, but the issues make those checks optional when the tool is installed and CI installs neither. Should CI run the oracles and make the differential checks required?
4. #2 is a single unsplit issue that five other issues wait on (#13, #27, #28, #29, #30). Should it be decomposed like #1 and #3, with the shared CLI entry point landing first?
5. #27 (the adaptive frequency-sweep sampler) is not in the README plan. Is it in scope for this crate, and if so where does it sit relative to plan items 3 to 5?
