# Work Log

Chronological record of completed work in this repository, maintained by the Guide role.

Entries are grouped by date, newest first. Each entry references the merged PR or closed issue.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->

## Archives

## Entries

### 2026-12-29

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
