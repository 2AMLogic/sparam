//! Adaptive frequency-sweep planning for solvers that are expensive per
//! frequency point.
//!
//! The solver is a callback, [`adaptive_sweep`], or an external process driven
//! through [`AdaptiveSweepPlanner`]: ask for [`next_frequencies`], solve them
//! in any order, return them with [`record_samples`], repeat until the list is
//! empty, then call [`finish`]. A *round* is one such batch. Nothing is
//! analyzed until the whole round has arrived, so the plan does not depend on
//! the order or grouping in which its samples come back.
//!
//! [`next_frequencies`]: AdaptiveSweepPlanner::next_frequencies
//! [`record_samples`]: AdaptiveSweepPlanner::record_samples
//! [`finish`]: AdaptiveSweepPlanner::finish
//!
//! # Refinement
//!
//! The samples are fitted by a rational function with one denominator for all
//! `S_ij` (set-valued AAA; Nakatsukasa, Sète and Trefethen, *SIAM J. Sci.
//! Comput.* 40(3), 2018). Further fits each leave out about a quarter of the
//! interior samples. The *estimated error* of an interval between neighbouring
//! samples is the largest disagreement between the full fit and those, over
//! points inside the interval:
//!
//! * `|r_ij − r′_ij| / max(|r_ij|, floor)` for every entry, with
//!   [`magnitude_floor`](AdaptiveConfig::magnitude_floor), and
//! * `|Q − Q′| / max(|Q|, 1)` for one- and two-ports, unless
//!   [`q_mode`](AdaptiveConfig::q_mode) is `None`.
//!
//! Each round solves one point in each of the worst intervals, up to
//! [`batch_size`](AdaptiveConfig::batch_size) of them: those whose estimate
//! exceeds `rel_tol`, and at least two as a check. The sweep has converged when no interval does *and* the
//! samples of the last round were each predicted within `rel_tol` by the fit
//! made before they were solved. The estimate is a heuristic: a feature that
//! leaves no trace in any sample cannot be found, so the seed grid must be
//! fine enough to notice every resonance.
//!
//! # Guardrails
//!
//! An interval is *suspect*, and is refined first, if the fit misses a solved
//! sample at one of its ends by more than `rel_tol`, has a pole in
//! the unstable half plane close to it (a Froissart doublet, or data that no
//! causal network produces), is not finite inside it, or exceeds
//! `σmax(S) = 1 + tol` between two passive samples. Interpolated output in a
//! suspect interval is the straight line between its two solved samples, as is
//! any single point that fails the last two tests. A straight line between
//! passive matrices is passive. [`Diagnostics`] counts these fallbacks.
//! Excursions of the samples themselves are reported, not hidden.
//!
//! # Figures
//!
//! `Q_max`, `f_Qmax` and `SRF` are those of [`passives::extract`] on the
//! interpolant, on a grid of [`FIGURE_POINTS`] points with the neighbourhood
//! of the peak sampled again. [`Figures::boundary_limited_peak`] is set when
//! that peak is at `f_max_hz` with `Q` still rising: the true peak lies above
//! the sweep, or at least has not been seen to turn over. Ports beyond two
//! have no [`Figures`].

mod rational;

use std::fmt;

use serde_json::{json, Value};

use crate::checks::{passivity_with_limit, Passivity};
use crate::network::{s_to_y, Complex, ComplexMatrix, Network, NetworkError};
use crate::passives::{self, Mode};
use rational::Barycentric;

/// Schema version of [`AdaptiveSweepResult::to_json`] and
/// [`AdaptiveSweepPlanner::to_json`].
pub const SCHEMA_VERSION: u32 = 1;
/// Grid points on which [`Figures`] are read from the interpolant.
pub const FIGURE_POINTS: usize = 1001;
/// Steps across the two grid intervals around the peak of `Q`.
const ZOOM_STEPS: usize = 100;
/// Fits that each leave out some samples.
const FOLDS: usize = 4;
/// Points tested inside each interval.
const PROBES: usize = 7;

/// The scattering matrix of one solved frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkPoint {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// `S`, referred to [`AdaptiveConfig::references`].
    pub s: ComplexMatrix,
}

/// Placement of the seed grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Spacing {
    /// Equal steps in frequency.
    #[default]
    Linear,
    /// Equal ratios of frequency; needs `f_min_hz > 0`.
    Log,
}

/// Settings of a sweep. [`AdaptiveConfig::new`] gives the defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveConfig {
    /// Lowest frequency in hertz.
    pub f_min_hz: f64,
    /// Highest frequency in hertz.
    pub f_max_hz: f64,
    /// Reference impedance of every port in ohms; its length is the port count.
    pub references: Vec<f64>,
    /// Size of the seed grid (default 9).
    pub min_points: usize,
    /// Placement of the seed grid.
    pub spacing: Spacing,
    /// Target relative error (default `5e-4`).
    pub rel_tol: f64,
    /// Smallest magnitude an entry's error is measured against (default `1e-2`).
    pub magnitude_floor: f64,
    /// Most frequencies ever requested (default 100).
    pub max_evaluations: usize,
    /// Most rounds, the seed included (default 30).
    pub max_rounds: usize,
    /// Most frequencies in a round after the seed (default 2). Larger values
    /// use more workers at once and usually more solves.
    pub batch_size: usize,
    /// Drive whose `Q` steers refinement and is reported (default
    /// [`Mode::SingleEnded`]). `None` for data where `Q` means nothing, such as
    /// a filter. Ignored beyond two ports.
    pub q_mode: Option<Mode>,
    /// Allowed excess of `σmax(S)` over 1 (default `1e-8`).
    pub passivity_tolerance: f64,
    /// Most entries in any diagnostic list (default 20).
    pub max_diagnostics: usize,
}

impl AdaptiveConfig {
    /// The default settings for `[f_min_hz, f_max_hz]`.
    pub fn new(f_min_hz: f64, f_max_hz: f64, references: Vec<f64>) -> Self {
        Self {
            f_min_hz,
            f_max_hz,
            references,
            min_points: 9,
            spacing: Spacing::Linear,
            rel_tol: 5e-4,
            magnitude_floor: 1e-2,
            max_evaluations: 100,
            max_rounds: 30,
            batch_size: 2,
            q_mode: Some(Mode::SingleEnded),
            passivity_tolerance: 1e-8,
            max_diagnostics: 20,
        }
    }

    /// The drive that applies to this port count.
    fn drive(&self) -> Option<Mode> {
        match (self.references.len(), self.q_mode) {
            (1, Some(Mode::SingleEnded)) => Some(Mode::SingleEnded),
            (2, mode) => mode,
            _ => None,
        }
    }

    fn validate(&self) -> Result<(), AdaptiveError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let invalid = |what| Err(AdaptiveError::Config(what));
        if !(self.f_min_hz >= 0.0 && self.f_min_hz < self.f_max_hz && self.f_max_hz.is_finite()) {
            return invalid("need 0 <= f_min_hz < f_max_hz, both finite");
        }
        if self.spacing == Spacing::Log && self.f_min_hz == 0.0 {
            return invalid("log spacing needs f_min_hz > 0");
        }
        if self.references.is_empty() || !self.references.iter().all(|&z| positive(z)) {
            return invalid("references must be non-empty, finite and positive");
        }
        if self.min_points < 3 || self.max_evaluations < 2 || self.max_rounds == 0 {
            return invalid("need min_points >= 3, max_evaluations >= 2, max_rounds >= 1");
        }
        if self.batch_size == 0 {
            return invalid("batch_size must be at least 1");
        }
        if !positive(self.rel_tol) || !positive(self.magnitude_floor) {
            return invalid("rel_tol and magnitude_floor must be positive");
        }
        if !(self.passivity_tolerance >= 0.0 && self.passivity_tolerance.is_finite()) {
            return invalid("passivity_tolerance must be finite and non-negative");
        }
        Ok(())
    }

    fn grid(&self, count: usize) -> Vec<f64> {
        let (lo, hi) = (self.f_min_hz, self.f_max_hz);
        (0..count)
            .map(|i| {
                let t = i as f64 / (count - 1) as f64;
                if i == 0 {
                    lo
                } else if i == count - 1 {
                    hi
                } else if self.spacing == Spacing::Log {
                    lo * (hi / lo).powf(t)
                } else {
                    lo + (hi - lo) * t
                }
            })
            .collect()
    }
}

/// Why a sweep could not be planned or finished.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AdaptiveError {
    /// The configuration is not usable.
    Config(&'static str),
    /// A recorded frequency is not one of the outstanding requests, or appears
    /// twice.
    Unrequested {
        /// The offending frequency.
        frequency_hz: f64,
    },
    /// A recorded matrix has the wrong shape or a non-finite entry.
    Sample {
        /// Its frequency.
        frequency_hz: f64,
    },
    /// Fewer than two samples have been recorded.
    TooFewSamples,
    /// The output grid is empty, not strictly increasing, or leaves the sweep.
    OutputGrid,
    /// Saved planner state that cannot be restored.
    State,
    /// A network operation failed.
    Network(NetworkError),
}

impl fmt::Display for AdaptiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(what) => write!(f, "invalid sweep configuration: {what}"),
            Self::Unrequested { frequency_hz } => {
                write!(f, "{frequency_hz} Hz is not an outstanding request")
            }
            Self::Sample { frequency_hz } => write!(
                f,
                "sample at {frequency_hz} Hz has the wrong shape or a non-finite entry"
            ),
            Self::TooFewSamples => f.write_str("fewer than two samples have been recorded"),
            Self::OutputGrid => f.write_str(
                "output frequencies must be non-empty, strictly increasing and inside the sweep",
            ),
            Self::State => f.write_str("saved planner state is not valid"),
            Self::Network(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for AdaptiveError {}

impl From<NetworkError> for AdaptiveError {
    fn from(error: NetworkError) -> Self {
        Self::Network(error)
    }
}

/// Where a sweep stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Requests are outstanding.
    InProgress,
    /// The error estimate and the last round meet `rel_tol`.
    Converged,
    /// `max_evaluations` frequencies were requested without converging.
    EvaluationLimit,
    /// `max_rounds` rounds were run without converging.
    RoundLimit,
    /// The intervals left to refine are too narrow to hold another `f64`.
    Stalled,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Converged => "converged",
            Self::EvaluationLimit => "evaluation_limit",
            Self::RoundLimit => "round_limit",
            Self::Stalled => "stalled",
        }
    }
}

/// Why an interval is interpolated linearly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suspicion {
    /// The fit has a pole in the unstable half plane beside the interval.
    UnstablePole,
    /// The fit is not finite inside the interval.
    NonFinite,
    /// The fit is not passive between two passive samples.
    Passivity,
    /// The fit misses a solved sample at an end by more than `rel_tol`: the
    /// data is not smooth there.
    Misfit,
}

impl Suspicion {
    fn name(self) -> &'static str {
        match self {
            Self::UnstablePole => "unstable_pole",
            Self::NonFinite => "non_finite",
            Self::Passivity => "passivity",
            Self::Misfit => "misfit",
        }
    }
}

/// A suspect interval between two solved frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuspectInterval {
    /// Its lower end in hertz.
    pub start_hz: f64,
    /// Its upper end in hertz.
    pub stop_hz: f64,
    /// Why.
    pub reason: Suspicion,
}

/// Peak `Q` and self-resonance of a one- or two-port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Figures {
    /// `(Q_max, f_Qmax)`, as [`passives::Extraction::q_max`].
    pub q_max: Option<(f64, f64)>,
    /// Self-resonant frequency, as [`passives::Extraction::srf_hz`].
    pub srf_hz: Option<f64>,
    /// `Q_max` is at `f_max_hz` and still rising: extend the sweep.
    pub boundary_limited_peak: bool,
}

/// What a sweep found out about itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    /// Where the sweep stands.
    pub status: Status,
    /// Solved samples.
    pub evaluations: usize,
    /// Completed rounds.
    pub rounds: usize,
    /// Largest estimated relative error over all intervals. Infinite if no
    /// estimate exists: a suspect interval or too few samples.
    pub max_estimated_error: f64,
    /// Number of suspect intervals.
    pub total_suspect_intervals: usize,
    /// The first [`AdaptiveConfig::max_diagnostics`] of them.
    pub suspect_intervals: Vec<SuspectInterval>,
    /// Output points that are linear interpolations.
    pub fallback_points: usize,
    /// Passivity of the solved samples.
    pub sample_passivity: Passivity,
    /// Passivity of the interpolated output.
    pub interpolated_passivity: Passivity,
    /// `None` beyond two ports or with [`AdaptiveConfig::q_mode`] `None`.
    pub figures: Option<Figures>,
    /// The [`AdaptiveConfig::max_diagnostics`] the lists were cut to.
    pub diagnostic_limit: usize,
}

/// Result of a sweep.
#[derive(Debug, Clone)]
pub struct AdaptiveSweepResult {
    /// Exactly the solved samples, in frequency order.
    pub samples: Network,
    /// The interpolant on the requested output grid.
    pub interpolated: Network,
    /// Convergence, guardrails and figures.
    pub diagnostics: Diagnostics,
}

fn number(x: f64) -> Value {
    // JSON has no infinity or NaN; `Value::from` writes them as null.
    Value::from(x)
}

fn passivity_json(p: &Passivity) -> Value {
    json!({
        "passive": p.violating_samples == 0 && p.undetermined_samples == 0,
        "max_sigma": p.max_sigma.map(|(sigma, hz)| json!({
            "sigma": number(sigma),
            "frequency_hz": hz,
        })),
        "violating_samples": p.violating_samples,
        "undetermined_samples": p.undetermined_samples,
        "total_intervals": p.total_intervals,
        "intervals": p.intervals.iter().map(|i| json!({
            "start_hz": i.start_hz,
            "stop_hz": i.stop_hz,
            "samples": i.samples,
            "max_sigma": number(i.max_sigma),
            "max_sigma_hz": i.max_sigma_hz,
        })).collect::<Vec<_>>(),
    })
}

impl AdaptiveSweepResult {
    /// A deterministic summary; lists hold at most
    /// [`AdaptiveConfig::max_diagnostics`] entries beside their total count.
    /// The matrices are in [`Self::samples`] and [`Self::interpolated`].
    pub fn to_json(&self) -> Value {
        let d = &self.diagnostics;
        let limit = d.diagnostic_limit;
        let frequencies = self.samples.frequencies();
        json!({
            "schema_version": SCHEMA_VERSION,
            "status": d.status.name(),
            "converged": d.status == Status::Converged,
            "evaluations": d.evaluations,
            "rounds": d.rounds,
            "max_estimated_error": number(d.max_estimated_error),
            "total_sample_frequencies": frequencies.len(),
            "sample_frequencies_hz": &frequencies[..frequencies.len().min(limit)],
            "output_points": self.interpolated.sample_count(),
            "fallback_points": d.fallback_points,
            "total_suspect_intervals": d.total_suspect_intervals,
            "suspect_intervals": d.suspect_intervals.iter().map(|i| json!({
                "start_hz": i.start_hz,
                "stop_hz": i.stop_hz,
                "reason": i.reason.name(),
            })).collect::<Vec<_>>(),
            "sample_passivity": passivity_json(&d.sample_passivity),
            "interpolated_passivity": passivity_json(&d.interpolated_passivity),
            "figures": d.figures.map(|f| json!({
                "q_max": f.q_max.map(|(q, hz)| json!({"q": number(q), "frequency_hz": hz})),
                "srf_hz": f.srf_hz,
                "boundary_limited_peak": f.boundary_limited_peak,
            })),
        })
    }
}

/// Runs a whole sweep against `solve`, one frequency at a time, and
/// interpolates onto `output_frequencies`.
pub fn adaptive_sweep<E>(
    config: AdaptiveConfig,
    output_frequencies: &[f64],
    mut solve: impl FnMut(f64) -> Result<NetworkPoint, E>,
) -> Result<AdaptiveSweepResult, SweepError<E>> {
    let mut planner = AdaptiveSweepPlanner::new(config).map_err(SweepError::Sweep)?;
    planner
        .check_output(output_frequencies)
        .map_err(SweepError::Sweep)?;
    loop {
        let batch = planner.next_frequencies();
        if batch.is_empty() {
            break;
        }
        for frequency_hz in batch {
            let point = solve(frequency_hz).map_err(|source| SweepError::Solve {
                frequency_hz,
                source,
            })?;
            planner
                .record_samples(&[point])
                .map_err(SweepError::Sweep)?;
        }
    }
    planner
        .finish(output_frequencies)
        .map_err(SweepError::Sweep)
}

/// Why [`adaptive_sweep`] stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum SweepError<E> {
    /// The callback failed.
    Solve {
        /// The frequency it was asked for.
        frequency_hz: f64,
        /// Its error.
        source: E,
    },
    /// The planner rejected the configuration, grid or a sample.
    Sweep(AdaptiveError),
}

impl<E: fmt::Display> fmt::Display for SweepError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Solve {
                frequency_hz,
                source,
            } => write!(f, "solver failed at {frequency_hz} Hz: {source}"),
            Self::Sweep(error) => error.fmt(f),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for SweepError<E> {}

/// One interval between neighbouring samples.
struct Interval {
    /// Estimated relative error.
    error: f64,
    /// Where the estimate is largest, as a fraction of the interval.
    worst: f64,
    suspicion: Option<Suspicion>,
}

/// The fit to the current samples and its error estimate.
struct Analysis {
    model: Barycentric,
    intervals: Vec<Interval>,
}

/// The step-by-step form of a sweep.
#[derive(Debug, Clone)]
pub struct AdaptiveSweepPlanner {
    config: AdaptiveConfig,
    /// Solved samples of completed rounds, in frequency order.
    samples: Vec<NetworkPoint>,
    /// Frequencies of this round, ascending, with those already recorded.
    pending: Vec<(f64, Option<NetworkPoint>)>,
    /// Model predictions for this round's frequencies.
    predicted: Vec<Vec<Complex<f64>>>,
    /// Samples of completed rounds, round by round, for saving the state.
    history: Vec<Vec<NetworkPoint>>,
    requested: usize,
    status: Status,
}

impl AdaptiveSweepPlanner {
    /// Plans the seed round.
    pub fn new(config: AdaptiveConfig) -> Result<Self, AdaptiveError> {
        config.validate()?;
        let seed = config.grid(config.min_points.min(config.max_evaluations));
        if seed.windows(2).any(|w| w[1] <= w[0]) {
            return Err(AdaptiveError::Config("the band is too narrow for the seed"));
        }
        Ok(Self {
            requested: seed.len(),
            pending: seed.into_iter().map(|f| (f, None)).collect(),
            samples: Vec::new(),
            predicted: Vec::new(),
            history: Vec::new(),
            status: Status::InProgress,
            config,
        })
    }

    /// The frequencies of this round that have not been recorded yet,
    /// ascending. Empty once the sweep has ended.
    pub fn next_frequencies(&self) -> Vec<f64> {
        self.pending
            .iter()
            .filter(|(_, point)| point.is_none())
            .map(|&(f, _)| f)
            .collect()
    }

    /// Where the sweep stands.
    pub fn status(&self) -> Status {
        self.status
    }

    /// Records solved frequencies of this round, in any order and grouping.
    /// Each frequency must be bit-for-bit one of [`Self::next_frequencies`].
    /// Nothing is recorded if any point is rejected.
    pub fn record_samples(&mut self, points: &[NetworkPoint]) -> Result<(), AdaptiveError> {
        let ports = self.config.references.len();
        let mut slots = Vec::with_capacity(points.len());
        for point in points {
            let frequency_hz = point.frequency_hz;
            let slot = self
                .pending
                .iter()
                .position(|(f, p)| *f == frequency_hz && p.is_none())
                .filter(|slot| !slots.contains(slot))
                .ok_or(AdaptiveError::Unrequested { frequency_hz })?;
            if point.s.shape() != (ports, ports)
                || !point.s.iter().all(|v| v.re.is_finite() && v.im.is_finite())
            {
                return Err(AdaptiveError::Sample { frequency_hz });
            }
            slots.push(slot);
        }
        for (slot, point) in slots.into_iter().zip(points) {
            self.pending[slot].1 = Some(point.clone());
        }
        if !self.pending.is_empty() && self.pending.iter().all(|(_, p)| p.is_some()) {
            self.complete_round();
        }
        Ok(())
    }

    /// Takes in a full round and plans the next one.
    fn complete_round(&mut self) {
        let round: Vec<NetworkPoint> = self.pending.drain(..).filter_map(|(_, p)| p).collect();
        // How badly the previous fit predicted each new sample.
        let misses: Vec<(f64, f64)> = round
            .iter()
            .zip(&self.predicted)
            .map(|(point, predicted)| {
                let miss = self.difference(predicted, point.s.as_slice());
                (point.frequency_hz, miss)
            })
            .collect();
        let verified = !misses.is_empty() && misses.iter().all(|m| m.1 <= self.config.rel_tol);
        self.samples.extend(round.iter().cloned());
        self.samples
            .sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
        self.history.push(round);

        let analysis = self.analyze();
        let tolerance = self.config.rel_tol;
        let refine = analysis.intervals.iter().any(|i| i.error > tolerance);
        if !refine && verified {
            self.status = Status::Converged;
            return;
        }
        if self.requested >= self.config.max_evaluations {
            self.status = Status::EvaluationLimit;
            return;
        }
        if self.history.len() >= self.config.max_rounds {
            self.status = Status::RoundLimit;
            return;
        }
        // Rank intervals by estimate, or by a miss at either end. With
        // nothing over tolerance, the two worst are solved as a check.
        let mut ranked: Vec<(f64, usize)> = analysis
            .intervals
            .iter()
            .enumerate()
            .map(|(k, interval)| {
                let ends = [
                    self.samples[k].frequency_hz,
                    self.samples[k + 1].frequency_hz,
                ];
                let miss = misses
                    .iter()
                    .filter(|m| ends.contains(&m.0))
                    .map(|m| m.1)
                    .fold(0.0, f64::max);
                (interval.error.max(miss), k)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let over = ranked.iter().filter(|r| r.0 > tolerance).count();
        let count = over
            .max(2)
            .min(self.config.batch_size)
            .min(self.config.max_evaluations - self.requested);
        let mut next = Vec::with_capacity(count);
        for &(_, k) in &ranked {
            if next.len() == count {
                break;
            }
            let (a, b) = (
                self.samples[k].frequency_hz,
                self.samples[k + 1].frequency_hz,
            );
            // Stay away from the ends, so intervals keep shrinking.
            let f = a + (b - a) * analysis.intervals[k].worst.clamp(0.25, 0.75);
            if f > a && f < b {
                next.push(f);
            }
        }
        if next.is_empty() {
            self.status = Status::Stalled;
            return;
        }
        next.sort_by(f64::total_cmp);
        self.predicted = next
            .iter()
            .map(|&f| analysis.model.evaluate(f / self.config.f_max_hz))
            .collect();
        self.requested += next.len();
        self.pending = next.into_iter().map(|f| (f, None)).collect();
    }

    /// Largest relative difference of `value` from `reference` over the
    /// entries, infinite if either is not finite.
    fn difference(&self, value: &[Complex<f64>], reference: &[Complex<f64>]) -> f64 {
        value
            .iter()
            .zip(reference)
            .map(|(v, r)| {
                let e = (v - r).norm() / r.norm().max(self.config.magnitude_floor);
                if e.is_finite() {
                    e
                } else {
                    f64::INFINITY
                }
            })
            .fold(0.0, f64::max)
    }

    fn fit(&self, keep: impl Fn(usize) -> bool) -> Barycentric {
        let (x, f): (Vec<f64>, Vec<&[Complex<f64>]>) = self
            .samples
            .iter()
            .enumerate()
            .filter(|(i, _)| keep(*i))
            .map(|(_, p)| (p.frequency_hz / self.config.f_max_hz, p.s.as_slice()))
            .unzip();
        Barycentric::fit(&x, &f, self.config.magnitude_floor)
    }

    fn matrix(&self, entries: Vec<Complex<f64>>) -> ComplexMatrix {
        let ports = self.config.references.len();
        ComplexMatrix::from_vec(ports, ports, entries)
    }

    /// `Q` of the input impedance in floating point, `None` if it has none.
    /// It only steers refinement; [`Figures`] come from [`passives`].
    fn q(&self, s: &ComplexMatrix, mode: Mode) -> Option<f64> {
        let y = s_to_y(s, &self.config.references).ok()?;
        let admittance = match mode {
            Mode::SingleEnded => y[(0, 0)],
            Mode::Differential => (y[(0, 0)] + y[(1, 1)] - y[(0, 1)] - y[(1, 0)]) / 4.0,
        };
        let z = admittance.inv();
        Some(z.im / z.re).filter(|q| q.is_finite())
    }

    /// Whether `σmax(S) <= 1 + tol`, to floating-point accuracy: the pivots of
    /// `(1 + tol)²·I − SᴴS` are not negative. The reported passivity of
    /// samples and output is that of [`checks`](crate::checks) instead; this
    /// is the cheap guard applied to every interpolated point.
    fn passive(&self, s: &ComplexMatrix) -> bool {
        const ROUNDOFF: f64 = 1e-12;
        let n = s.nrows();
        let mut h = -(s.adjoint() * s);
        let bound = (1.0 + self.config.passivity_tolerance).powi(2);
        for i in 0..n {
            h[(i, i)] += Complex::from(bound);
        }
        for k in 0..n {
            let pivot = h[(k, k)].re;
            let coupled = (k + 1..n).any(|i| h[(i, k)].norm() > ROUNDOFF.sqrt());
            let non_negative = pivot >= -ROUNDOFF;
            if !non_negative || (pivot <= ROUNDOFF && coupled) {
                return false;
            }
            if pivot <= ROUNDOFF {
                continue;
            }
            for i in k + 1..n {
                for j in k + 1..n {
                    let correction = h[(i, k)] * h[(k, j)] / pivot;
                    h[(i, j)] -= correction;
                }
            }
        }
        true
    }

    fn analyze(&self) -> Analysis {
        let count = self.samples.len();
        let scale = self.config.f_max_hz;
        let model = self.fit(|_| true);
        let folds = FOLDS.min(count.saturating_sub(2));
        let others: Vec<Barycentric> = (0..folds)
            .map(|fold| self.fit(|i| i == 0 || i == count - 1 || (i - 1) % folds != fold))
            .collect();
        let poles = model.poles();
        let passive: Vec<bool> = self.samples.iter().map(|p| self.passive(&p.s)).collect();
        // The fits can agree with each other and still all miss the data.
        let fitted: Vec<bool> = self
            .samples
            .iter()
            .map(|p| {
                let value = model.evaluate(p.frequency_hz / scale);
                self.difference(&value, p.s.as_slice()) <= self.config.rel_tol
            })
            .collect();
        let mut intervals = Vec::with_capacity(count.saturating_sub(1));
        for (k, pair) in self.samples.windows(2).enumerate() {
            let a = pair[0].frequency_hz / scale;
            let width = pair[1].frequency_hz / scale - a;
            let mut suspicion = (!(fitted[k] && fitted[k + 1])).then_some(Suspicion::Misfit);
            let mut probes: Vec<f64> = (1..=PROBES)
                .map(|i| i as f64 / (PROBES + 1) as f64)
                .collect();
            for &(pole, residue) in &poles {
                let t = (pole.re - a) / width;
                if !(0.0..=1.0).contains(&t) || pole.im.abs() >= width {
                    continue;
                }
                // Look at every resonance where it is sharpest.
                probes.push(t);
                // With frequency as the variable, a causal and stable
                // response has its poles above the real axis. A pole whose
                // largest contribution is negligible does no harm.
                if pole.im <= 0.0
                    && residue
                        > 0.1 * self.config.rel_tol * self.config.magnitude_floor * pole.im.abs()
                {
                    suspicion = Some(Suspicion::UnstablePole);
                }
            }
            let mut error = if others.is_empty() {
                f64::INFINITY
            } else {
                0.0
            };
            let mut worst = 0.5;
            for t in probes {
                let x = a + width * t;
                let value = model.evaluate(x);
                if !value.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                    suspicion = Some(Suspicion::NonFinite);
                    continue;
                }
                let s = self.matrix(value);
                if passive[k] && passive[k + 1] && !self.passive(&s) {
                    suspicion = suspicion.or(Some(Suspicion::Passivity));
                }
                let q = self.config.drive().and_then(|mode| self.q(&s, mode));
                for other in &others {
                    let alternative = other.evaluate(x);
                    let mut difference = self.difference(&alternative, s.as_slice());
                    if let (Some(mode), Some(q)) = (self.config.drive(), q) {
                        if difference.is_finite() {
                            if let Some(p) = self.q(&self.matrix(alternative), mode) {
                                difference = difference.max((p - q).abs() / q.abs().max(1.0));
                            }
                        }
                    }
                    if difference > error {
                        error = difference;
                        worst = t;
                    }
                }
            }
            if suspicion.is_some() {
                error = f64::INFINITY;
                worst = 0.5;
            }
            intervals.push(Interval {
                error,
                worst,
                suspicion,
            });
        }
        Analysis { model, intervals }
    }

    fn check_output(&self, frequencies: &[f64]) -> Result<(), AdaptiveError> {
        let inside = |f: &f64| (self.config.f_min_hz..=self.config.f_max_hz).contains(f);
        if frequencies.is_empty()
            || !frequencies.iter().all(inside)
            || frequencies.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(AdaptiveError::OutputGrid);
        }
        Ok(())
    }

    /// The interpolant at `f`, and whether it is a linear fallback. `f` must
    /// lie within the samples.
    fn interpolate(&self, analysis: &Analysis, passive: &[bool], f: f64) -> (ComplexMatrix, bool) {
        let upper = self.samples.partition_point(|p| p.frequency_hz < f);
        let high = &self.samples[upper];
        if high.frequency_hz == f {
            return (high.s.clone(), false);
        }
        let k = upper - 1;
        let low = &self.samples[k];
        if analysis.intervals[k].suspicion.is_none() {
            let value = analysis.model.evaluate(f / self.config.f_max_hz);
            if value.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                let s = self.matrix(value);
                if !(passive[k] && passive[k + 1]) || self.passive(&s) {
                    return (s, false);
                }
            }
        }
        let t = (f - low.frequency_hz) / (high.frequency_hz - low.frequency_hz);
        let s = low
            .s
            .zip_map(&high.s, |a, b| a * Complex::from(1.0 - t) + b * t);
        (s, true)
    }

    fn network(
        &self,
        frequencies: Vec<f64>,
        matrices: Vec<ComplexMatrix>,
    ) -> Result<Network, NetworkError> {
        Network::new(frequencies, self.config.references.clone(), matrices)
    }

    fn figures(
        &self,
        analysis: &Analysis,
        passive: &[bool],
    ) -> Result<Option<Figures>, AdaptiveError> {
        let Some(mode) = self.config.drive() else {
            return Ok(None);
        };
        let extract = |mut grid: Vec<f64>| -> Result<_, AdaptiveError> {
            grid.sort_by(f64::total_cmp);
            grid.dedup();
            let matrices = grid
                .iter()
                .map(|&f| self.interpolate(analysis, passive, f).0)
                .collect();
            let network = self.network(grid, matrices)?;
            Ok((passives::extract(&network, mode)?, network))
        };
        let mut grid = self.config.grid(FIGURE_POINTS);
        grid.extend(self.samples.iter().map(|p| p.frequency_hz));
        let (coarse, network) = extract(grid)?;
        let grid = network.frequencies();
        let mut q_max = coarse.q_max;
        let mut boundary_limited_peak = false;
        if let Some((q, f)) = coarse.q_max {
            let i = grid.partition_point(|&g| g < f);
            if i + 1 == grid.len() {
                let below = &coarse.points[i - 1];
                boundary_limited_peak = q > below.q;
            }
            let (a, b) = (grid[i.saturating_sub(1)], grid[(i + 1).min(grid.len() - 1)]);
            let zoom = (0..=ZOOM_STEPS)
                .map(|n| a + (b - a) * n as f64 / ZOOM_STEPS as f64)
                .chain([f])
                .collect();
            q_max = extract(zoom)?.0.q_max;
        }
        Ok(Some(Figures {
            q_max,
            srf_hz: coarse.srf_hz,
            boundary_limited_peak,
        }))
    }

    /// Interpolates the samples so far onto `output_frequencies`, strictly
    /// increasing within the sweep. It may be called before the sweep ends,
    /// with [`Status::InProgress`], once the seed round, which includes both
    /// band edges, is complete.
    pub fn finish(&self, output_frequencies: &[f64]) -> Result<AdaptiveSweepResult, AdaptiveError> {
        self.check_output(output_frequencies)?;
        if self.samples.len() < 2 {
            return Err(AdaptiveError::TooFewSamples);
        }
        let analysis = self.analyze();
        let passive: Vec<bool> = self.samples.iter().map(|p| self.passive(&p.s)).collect();
        let mut matrices = Vec::with_capacity(output_frequencies.len());
        let mut fallback_points = 0;
        for &f in output_frequencies {
            let (s, fallback) = self.interpolate(&analysis, &passive, f);
            fallback_points += usize::from(fallback);
            matrices.push(s);
        }
        let interpolated = self.network(output_frequencies.to_vec(), matrices)?;
        let samples = self.network(
            self.samples.iter().map(|p| p.frequency_hz).collect(),
            self.samples.iter().map(|p| p.s.clone()).collect(),
        )?;
        let suspects: Vec<SuspectInterval> = analysis
            .intervals
            .iter()
            .zip(self.samples.windows(2))
            .filter_map(|(interval, pair)| {
                interval.suspicion.map(|reason| SuspectInterval {
                    start_hz: pair[0].frequency_hz,
                    stop_hz: pair[1].frequency_hz,
                    reason,
                })
            })
            .collect();
        let limit = self.config.max_diagnostics;
        let tolerance = self.config.passivity_tolerance;
        let diagnostics = Diagnostics {
            status: self.status,
            evaluations: self.samples.len(),
            rounds: self.history.len(),
            max_estimated_error: analysis
                .intervals
                .iter()
                .map(|i| i.error)
                .fold(0.0, f64::max),
            total_suspect_intervals: suspects.len(),
            suspect_intervals: suspects.into_iter().take(limit).collect(),
            fallback_points,
            sample_passivity: passivity_with_limit(&samples, tolerance, limit)
                .expect("validated tolerance"),
            interpolated_passivity: passivity_with_limit(&interpolated, tolerance, limit)
                .expect("validated tolerance"),
            figures: self.figures(&analysis, &passive)?,
            diagnostic_limit: limit,
        };
        Ok(AdaptiveSweepResult {
            samples,
            interpolated,
            diagnostics,
        })
    }

    /// The planner's state: its configuration and every recorded sample.
    /// [`Self::from_json`] restores it exactly.
    pub fn to_json(&self) -> Value {
        let c = &self.config;
        let point = |p: &NetworkPoint| {
            json!({
                "frequency_hz": p.frequency_hz,
                // Column-major `[re, im]` pairs.
                "s": p.s.iter().map(|v| [v.re, v.im]).collect::<Vec<_>>(),
            })
        };
        json!({
            "schema_version": SCHEMA_VERSION,
            "config": {
                "f_min_hz": c.f_min_hz,
                "f_max_hz": c.f_max_hz,
                "references": c.references,
                "min_points": c.min_points,
                "spacing": match c.spacing { Spacing::Linear => "linear", Spacing::Log => "log" },
                "rel_tol": c.rel_tol,
                "magnitude_floor": c.magnitude_floor,
                "max_evaluations": c.max_evaluations,
                "max_rounds": c.max_rounds,
                "batch_size": c.batch_size,
                "q_mode": c.q_mode.map(|m| match m {
                    Mode::SingleEnded => "single_ended",
                    Mode::Differential => "differential",
                }),
                "passivity_tolerance": c.passivity_tolerance,
                "max_diagnostics": c.max_diagnostics,
            },
            "rounds": self.history.iter()
                .map(|round| round.iter().map(point).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            "partial": self.pending.iter()
                .filter_map(|(_, p)| p.as_ref().map(point))
                .collect::<Vec<_>>(),
        })
    }

    /// Restores a planner saved by [`Self::to_json`] by replaying its rounds.
    pub fn from_json(state: &Value) -> Result<Self, AdaptiveError> {
        let config = parse_config(state).ok_or(AdaptiveError::State)?;
        let ports = config.references.len();
        let mut planner = Self::new(config)?;
        let rounds = state["rounds"].as_array().ok_or(AdaptiveError::State)?;
        for round in rounds.iter().chain([&state["partial"]]) {
            let points = round
                .as_array()
                .and_then(|r| r.iter().map(|p| parse_point(p, ports)).collect())
                .ok_or(AdaptiveError::State)?;
            let points: Vec<NetworkPoint> = points;
            planner.record_samples(&points)?;
        }
        Ok(planner)
    }
}

fn parse_point(value: &Value, ports: usize) -> Option<NetworkPoint> {
    let entries = value["s"]
        .as_array()?
        .iter()
        .map(|v| Some(Complex::new(v[0].as_f64()?, v[1].as_f64()?)))
        .collect::<Option<Vec<_>>>()?;
    (Some(entries.len()) == ports.checked_mul(ports)).then(|| NetworkPoint {
        frequency_hz: value["frequency_hz"].as_f64().unwrap_or(f64::NAN),
        s: ComplexMatrix::from_vec(ports, ports, entries),
    })
}

fn parse_config(state: &Value) -> Option<AdaptiveConfig> {
    if state["schema_version"].as_u64()? != u64::from(SCHEMA_VERSION) {
        return None;
    }
    let c = &state["config"];
    let float = |key: &str| c[key].as_f64();
    let size = |key: &str| c[key].as_u64().and_then(|v| usize::try_from(v).ok());
    Some(AdaptiveConfig {
        f_min_hz: float("f_min_hz")?,
        f_max_hz: float("f_max_hz")?,
        references: c["references"]
            .as_array()?
            .iter()
            .map(Value::as_f64)
            .collect::<Option<_>>()?,
        min_points: size("min_points")?,
        spacing: match c["spacing"].as_str()? {
            "linear" => Spacing::Linear,
            "log" => Spacing::Log,
            _ => return None,
        },
        rel_tol: float("rel_tol")?,
        magnitude_floor: float("magnitude_floor")?,
        max_evaluations: size("max_evaluations")?,
        max_rounds: size("max_rounds")?,
        batch_size: size("batch_size")?,
        q_mode: match c["q_mode"].as_str() {
            Some("single_ended") => Some(Mode::SingleEnded),
            Some("differential") => Some(Mode::Differential),
            None if c["q_mode"].is_null() => None,
            _ => return None,
        },
        passivity_tolerance: float("passivity_tolerance")?,
        max_diagnostics: size("max_diagnostics")?,
    })
}
