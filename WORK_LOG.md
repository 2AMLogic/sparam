# Work Log

Chronological record of completed work in this repository, maintained by the Guide role.

Entries are grouped by date, newest first. Each entry references the merged PR or closed issue.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->

## Archives

## Entries

### 2026-12-31

- **PR #96**: Reuse sorted_positions for the causality frequency permutation
- **PR #99**: Move owned residue matrices into canonical pole order
- **PR #97**: refactor: reuse two-port matrix helpers in noise conversions
- **PR #98**: Skip refinement matrix copies for scalar right_solve calls
- **Issue #86** (closed): Reuse sorted_positions for the causality frequency permutation
- **Issue #88** (closed): Move owned residue matrices during rational model ordering
- **Issue #80** (closed): Share two-port matrix validation and construction with noise conversions
- **Issue #92** (closed): Skip refinement matrix copies for scalar right_solve calls

### 2026-12-29

- **PR #94**: Expose Kramers-Kronig causality checking on the sparam CLI
- **PR #93**: Support direct scattering SPICE synthesis in sparam fit
- **PR #89**: feat: adaptive rational frequency-sweep sampler (sparam::adaptive)
- **PR #87**: feat: extract a two-port Π model for lossy spiral inductors
- **PR #84**: feat: extract signed coupling and power-transfer metrics for two-winding transformers
- **PR #82**: feat: add sparam fit, Touchstone to passive SPICE
- **PR #85**: feat: emit passive scattering models as SPICE subcircuits
- **PR #81**: feat: repair scattering passivity with verified gain scaling
- **PR #61**: feat: physicality checks, inductor figures and the sparam CLI
- **PR #67**: fix: check SVD factors before rank-truncated solves
- **PR #76**: feat: verify scattering passivity from DC to infinity
- **PR #77**: ci: require the ngspice subcircuit check in CI
- **PR #73**: test: share pole-residue fixture builders between passivity suites
- **PR #72**: refactor: reuse the checked frequency grid during passivity repair
- **PR #71**: feat: fit stable scattering S(s) models directly from S-parameters
- **PR #70**: feat: de-embed two-port fixtures with single-line and multiline TRL
- **PR #65**: Add phase, group delay and time-domain impulse, step and TDR analysis
- **PR #64**: Add two-port noise correlation algebra, noise circles and noisy composition
- **PR #58**: feat: resample networks onto a common frequency axis
- **Issue #91** (closed): Expose Kramers-Kronig causality checking on the sparam CLI
- **Issue #90** (closed): Support direct scattering (--formulation scattering) SPICE synthesis in sparam fit
- **Issue #27** (closed): Add adaptive rational frequency-sweep sampler for callback-driven EM solvers
- **Issue #28** (closed): Extract a physical two-port Π model for lossy spiral inductors
- **Issue #29** (closed): Extract signed coupling and power-transfer metrics for two-winding transformers
- **Issue #3** (closed): Implement Gustavsen-Semlyen rational vector fitting, passivity enforcement, and passive SPICE subcircuit synthesis
- **Issue #13** (closed): Expose Touchstone-to-SPICE fitting with the sparam fit CLI
- **Issue #79** (closed): Write a SPICE subcircuit from a passive scattering model
- **Issue #78** (closed): Repair fitted scattering models that are not passive
- **Issue #2** (closed): Add passivity, reciprocity, stability (Rollett K/mu), and spiral-inductor L/Q/SRF JSON analyzer CLI
- **Issue #60** (closed): Check SVD uses against nalgebra returning wrong factors for rank-deficient matrices
- **Issue #74** (closed): Verify that a fitted scattering model is passive at every frequency
- **Issue #75** (closed): Install ngspice in CI and require the SPICE subcircuit tests to run
- **Issue #66** (closed): Share the pole-residue fixture builders between the two passivity test suites
- **Issue #54** (closed): Reuse the checked frequency grid during passivity repair
- **Issue #68** (closed): Fit stable scattering S(s) models directly from S-parameters, including non-reciprocal and admittance-singular networks
- **Issue #69** (closed): Add 2-port Thru-Reflect-Line (TRL) and Multiline TRL error-box calibration and de-embedding verified against scikit-rf
- **Issue #63** (closed): Add unwrapped phase, group delay and band-limited time-domain impulse/step/TDR analysis, verified against scikit-rf
- **Issue #62** (closed): Add two-port noise correlation matrix algebra, noise circles and noisy cascade composition, verified against scikit-rf
- **Issue #50** (closed): Resample networks onto a common frequency axis
- **PR #57**: feat: emit SPICE subcircuits for verified passive admittance models
- **PR #52**: feat: mixed-mode conversion for any number of pairs, with inverse
- **PR #56**: feat: read and write Touchstone 2.0 files with per-port references
- **Issue #1** (closed): Add licence gate and Touchstone v1.1/v2.0 (.s1p-.sNp) lossless parser/writer with S/Y/Z/ABCD matrix conversions
- **Issue #12** (closed): Emit portable SPICE subcircuits for supported passive admittance models
- **Issue #49** (closed): Convert networks with any number of differential pairs to mixed mode
- **Issue #8** (closed): Extend Touchstone reader and writer to v2.0 with per-port references

### 2026-12-28

- **PR #55**: docs: bring README status and roadmap in line with the code
- **PR #53**: feat: connect arbitrary network ports with ideal wires
- **PR #47**: feat: repair passivity violations by perturbing fitted admittance residues
- **PR #46**: feat: report a Kramers-Kronig causality residual for sampled networks
- **PR #45**: feat: add Touchstone 1.x N-port reader and writer with noise data
- **PR #43**: test: check network conversions and rational fits against scikit-rf in CI
- **PR #44**: feat: verify continuous-frequency passivity of rational admittance models
- **PR #42**: build: declare workspace rust-version 1.90
- **PR #41**: feat: add two-port composition, port reduction and mixed-mode transforms
- **PR #38**: feat: add stable reciprocal rational admittance fits by vector fitting
- **PR #20**: feat: add N-port network model with S, Z and Y conversions
- **Issue #51** (closed): Bring the README status and roadmap in line with the code
- **Issue #48** (closed): Connect networks with any number of ports, port by port
- **Issue #11** (closed): Repair fitted admittance passivity violations by perturbing residues
- **Issue #40** (closed): Add a Kramers-Kronig causality residual for sampled networks
- **Issue #6** (closed): Implement Touchstone v1.1 N-port reader and writer including noise data
- **Issue #39** (closed): Check network conversions and rational fits against scikit-rf in CI
- **Issue #10** (closed): Verify continuous-frequency passivity of rational admittance models
- **Issue #25** (closed): Declare the workspace rust-version (MSRV is already 1.90)
- **Issue #7** (closed): Add two-port cascade and composition, port reduction and mixed-mode transforms
- **Issue #9** (closed): Fit stable reciprocal rational admittance models from N-port samples
- **Issue #5** (closed): Implement N-port network model, S/Y/Z conversions and reference renormalization

### 2026-12-27

- **PR #36**: Bump Repo Skills 0.29.29 -> 0.31.2

### 2026-12-22

- **PR #31**: Bump Repo Skills 0.29.27 -> 0.29.29

### 2026-12-21

- **PR #33**: docs: write the roadmap

### 2026-12-20

- **PR #24**: fix: recognise more copyleft declaration forms in the licence gate
- **Issue #21** (closed): Licence gate still accepts several copyleft header forms
- **PR #22**: fix: detect copyleft declarations after a copyright notice
- **PR #18**: test: stage the in-spec compound licence fixture in the gate selftest
- **Issue #16** (closed): Licence gate accepts a copyleft declaration preceded by a copyright notice
- **Issue #17** (closed): Licence gate self-test: compound-field-in-spec case asserts nothing
- **PR #15**: chore: add clean-room licence gate to CI
- **Issue #4** (closed): Enforce clean-room dependency licences and spec-route isolation in CI
