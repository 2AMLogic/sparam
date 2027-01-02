# Roadmap

`sparam` is a from-scratch, MIT-licensed Rust library and command-line tool for
N-port Touchstone (`.sNp`) S-parameter networks. It turns frequency-domain
tables from electromagnetic solvers into passive SPICE subcircuits, checked in
`ngspice` AC and transient runs, and reports structured JSON RF metrics
([`README.md`](README.md) §Why build this). The deliverable is the five-step
plan in [`README.md`](README.md) §The plan, every module tested against cases
with known exact answers and checked differentially against `scikit-rf` and
`ngspice` run as external black-box oracles.

Status as of 2027-01-02, `main` @ `b21ca38`. This file orders the work. It is
not the plan itself, which is [`README.md`](README.md) §The plan, nor the rules,
which are in [`CLAUDE.md`](CLAUDE.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
Scope and acceptance criteria of record live in the issues linked below.
`WORK_PLAN.md` is a generated snapshot of tracker labels, not direction.

## Where it stands

Every plan item in [`README.md`](README.md) §The plan has a part on `main`, in
the library or the `sparam` command-line tool. [`README.md`](README.md) §Status
lists what works and its limits.

Done and on `main`, grouped by plan item:

- **Plan item 1, licence gate and Touchstone.** The clean-room licence
  boundary, the spec route for copyleft sources and the CI licence gate (#4,
  hardened by #16, #17 and #21); the Touchstone 1.x reader and writer,
  including noise data (#6); and Touchstone 2.0 with per-port references (#8).
- **Plan item 2, network algebra.** The N-port network model, S/Y/Z
  conversions and reference renormalization (#5); two-port composition, port
  reduction and four-port mixed-mode transforms (#7); pairwise port
  connections within and between networks (#48); mixed-mode conversion for any
  number of differential pairs (#49); resampling onto a common frequency axis
  (#50); and two-port thru-reflect-line and multiline TRL calibration, fixture
  de-embedding and line propagation constant (#69).
- **Plan item 3, physicality and RF figures.** Sampled passivity,
  reciprocity, Rollett `K` / `mu` stability, `L(f)`, `Q(f)`, `SRF` and the
  `check` and `inductor` subcommands (#2); the Kramers-Kronig causality
  residual (#40) and its `causality` subcommand (#91); the physical two-port Π
  model for lossy spiral inductors and the `pi` subcommand (#28); and signed
  coupling and power-transfer figures for two-winding transformers and the
  `transformer` subcommand (#29).
- **Plan item 4, rational vector fitting.** Stable reciprocal rational
  admittance fits (#9); continuous-frequency passivity verification of fitted
  admittance models (#10); passivity repair by residue perturbation (#11),
  reusing the checked frequency grid (#54); direct scattering `S(s)` fits,
  including non-reciprocal and admittance-singular networks (#68); and
  scattering passivity verification (#74) and repair (#78).
- **Plan item 5, passive SPICE subcircuits.** Portable subcircuits from `R`,
  `C` and `G` primitives only (#12); a subcircuit from a passive scattering
  model (#79); and the `sparam fit` command (#13) with
  `--formulation scattering` (#90).
- **Outside the plan.** The adaptive rational frequency-sweep sampler for
  callback-driven EM solvers, `sparam::adaptive` (#27); two-port noise
  correlation algebra, noise circles and noisy composition (#62); and
  band-limited time-domain phase, group delay, impulse, step and TDR analysis,
  `sparam::time_domain` (#63).
- **CI and internal work.** The minimum-Rust-version job (#25); the
  `scikit-rf` differential check (#39) and the `ngspice` AC and transient
  check of the emitted subcircuits (#75), each required by CI on
  `ubuntu-24.04`; checked singular-value decompositions before rank-truncated
  solves (#60); and less duplicated code and fewer matrix copies (#66, #80,
  #86, #88 and #92).
- The parent issues #1 (plan items 1 and 2) and #3 (plan items 4 and 5),
  closed once their children landed.

Not on `main`:

- Removal of lumped open and short fixtures by the four two-port methods
  (#30). PR #83 is held; see [Blocked and waiting](#blocked-and-waiting).
- The time-domain analysis on the command line (#105).
- Foster or Cauer netlists and impedance-form `Z(s)` models: `sparam::spice`
  writes admittance and scattering models only (open question 1).
- Verification of the emitted subcircuits in `capsaicin` AC and transient
  runs. The `SPARAM_CAPSAICIN` test hook is in place; `capsaicin` does not
  simulate decks yet.
- Any specification under `docs/specs/` beyond its README.
- A release. The workspace version is `0.0.0` ([`Cargo.toml`](Cargo.toml)).

## Now

- **Time-domain analysis on the command line** (#105): a subcommand for
  unwrapped phase, group delay, impulse and step responses and the TDR
  impedance profile. Being built.

## Next

Nothing approved and unblocked is queued. #30 is next once its hold lifts.

## Later

Nothing filed beyond #30 and its parent #26, both under
[Blocked and waiting](#blocked-and-waiting).

## Blocked and waiting

- **Remove RF pad and lead fixtures with four two-port de-embedding methods**
  (#30). PR #83 is open, labelled `loom:changes-requested`, `loom:blocked` and
  `loom:operator`, and conflicts with `main`. It is held for a human at the
  Doctor-cycle cap, after five reviewed heads in a row drew a blocking verdict.
  The latest review leaves two findings open in the shared output publisher,
  and the `Cargo.toml` dependency change carries a critical-file hold. It
  waits on a human to review or close it, to release the hold, or to grant one
  more Doctor cycle.
- #26, the parent of the Π-model and transformer issues above and of #30,
  waits on #30.
- Plan item 5's `capsaicin` AC and transient runs wait on `capsaicin`
  simulating decks. Unfiled.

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

1. Plan item 5 names Foster and Cauer netlists matching fitted `Y(s)`/`Z(s)`, while everything delivered under #3 fits and emits admittance or scattering models, from `R`, `C` and `G` elements only. Are impedance-form fitting and Cauer synthesis wanted, or should the README plan be narrowed to what #3 delivered?
