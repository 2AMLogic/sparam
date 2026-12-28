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

Status as of 2026-12-28, `main` @ `bd91ffb`. This file orders the work. It is
not the plan itself, which is [`README.md`](README.md) §The plan, nor the rules,
which are in [`CLAUDE.md`](CLAUDE.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
Scope and acceptance criteria of record live in the issues linked below.
`WORK_PLAN.md` is a generated snapshot of tracker labels, not direction.

## Where it stands

The library covers much of plan items 1 to 4 of [`README.md`](README.md)
§The plan. [`README.md`](README.md) §Status lists what works and its limits.

Done and on `main`:

- The clean-room licence boundary, the spec route for copyleft sources and the
  CI licence gate (#4, hardened by #16, #17 and #21).
- Format, clippy, test and minimum-Rust-version (#25) jobs
  ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
- N-port network model, S/Y/Z conversions and reference renormalization (#5).
- Touchstone 1.x reader and writer, including noise data (#6).
- Two-port composition, port reduction and four-port mixed-mode transforms (#7).
- Stable reciprocal rational admittance fits (#9).
- Continuous-frequency passivity verification of fitted models (#10).
- Passivity repair by residue perturbation (#11).
- Kramers-Kronig causality residual for sampled networks (#40).
- A `scikit-rf` differential check, required by CI on `ubuntu-24.04` (#39).

Not on `main`:

- A command-line tool, SPICE emission, or inductor and transformer figures.
- Any `ngspice` check.
- Any specification under `docs/specs/` beyond its README.
- A release. The workspace version is `0.0.0` ([`Cargo.toml`](Cargo.toml)).

## Now

- **Touchstone v2.0 with per-port references** (#8). Being built. It is the
  last open child of #1, which is plan items 1 and 2.
- **Connect networks with any number of ports** (#48). Being built.
- **Mixed-mode conversion for any number of differential pairs** (#49). Being
  built.

## Next

- **Resample networks onto a common frequency axis** (#50).
- **Emit portable SPICE subcircuits from `R`, `L`, `C`, `G` primitives only**
  (#12), plan item 5. The fit and verification it needs are on `main`.
- **Reuse the checked frequency grid during passivity repair** (#54), a
  proposed simplification.

## Later

- **Physicality checks, inductor figures and the `sparam` CLI** (#2): sampled
  passivity, reciprocity, Rollett `K` / `mu` stability, `L(f)`, `Q(f)`, `SRF`,
  and the `check` and `inductor` subcommands. Plan item 3. Needs #1. It also
  provides the CLI binary that #13, #28, #29 and #30 extend.
- **The `sparam fit` CLI** (#13). Needs #2, #8 and #12.
- **Passive characterization between #2 and #7** (#26): a physical two-port Π
  model for lossy spiral inductors (#28), signed coupling and power-transfer
  figures for two-winding transformers (#29), and open, short, open-short and
  short-open de-embedding (#30). These need #2.
- **Adaptive rational frequency-sweep sampler** (#27). Its quality-factor
  criteria need #2.

## Blocked and waiting

- #2 waits on #1, and so on #8. #13, #27, #28, #29 and #30 wait on #2.
- #1, #3 and #26 are parent issues, held until all their children land.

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

1. Plan item 5 names Foster and Cauer netlists matching fitted `Y(s)`/`Z(s)`, while #9 to #12 cover admittance models only. Are impedance-form fitting and Cauer synthesis wanted, or should the README plan be narrowed to what #3 delivers?
2. The README plan calls for differential checks against `ngspice` as well as `scikit-rf`. CI requires the `scikit-rf` check (#39) but installs no `ngspice`. Should CI run `ngspice` and make those checks required?
3. #2 is a single unsplit issue that other issues wait on (#13, #27, #28, #29, #30). Should it be decomposed like #1 and #3, with the shared CLI entry point landing first?
4. #27 (the adaptive frequency-sweep sampler) is not in the README plan. Is it in scope for this crate, and if so where does it sit relative to plan items 3 to 5?
