//! Kramers-Kronig causality residual of a sampled [`Network`].
//!
//! This reports a residual and how much of it the method can resolve. It never
//! rejects a network.
//!
//! # Method
//!
//! The generalized (subtracted) dispersion relations of P. Triverio and
//! S. Grivet-Talocia, "Robust causality characterization via generalized
//! dispersion relations," *IEEE Trans. Adv. Packag.*, vol. 31, no. 3,
//! pp. 579–593, 2008. Each scattering entry `H(ω) = S_ij(jω)` is treated on
//! its own. The impulse response is taken to be real, so `H(−ω) = H(ω)*`.
//!
//! Choose `q` subtraction frequencies `ω_k` among the samples, symmetric about
//! zero, let `L(ω)` be the Lagrange polynomial through `H(ω_k)` and
//! `Π(ω) = Π_k (ω − ω_k)`. If `H` is causal and bounded, then
//! `G = (H − L)/Π` satisfies `G(ω) = (1/jπ) · PV∫ G(ω')/(ω − ω') dω'`, and the
//! residual is
//!
//! ```text
//! r(ω) = H(ω) − L(ω)
//!        − (Π(ω)/jπ) · [ PV∫_{|ω'|≤ω_max} G(ω')/(ω − ω') dω'
//!                        − ∫_{|ω'|>ω_max} L(ω')/(Π(ω')·(ω − ω')) dω' ]
//! ```
//!
//! `ω_max` is the highest sample. The first integral covers the sampled band.
//! The second is the part of the integral above the band that involves only the
//! known polynomial `L`; it is evaluated in closed form. The part that involves
//! `H` above `ω_max` is unknown and left out, so `r` of causal data need not be
//! zero.
//!
//! The subtraction frequencies are the samples nearest to the Chebyshev points
//! of the band, as the paper recommends. The division by `Π` makes the integral
//! insensitive to what `H` does far outside the band.
//!
//! # What the estimate covers
//!
//! Each residual comes with two error terms, and is significant only if it
//! exceeds their sum ([`CausalityResidual::estimate`]).
//!
//! * **Truncation.** The samples stop at `ω_max`. The part of the integral that
//!   involves the unknown `H` above `ω_max` is bounded under one
//!   assumption: **`|H(ω)| ≤ M` for every `|ω| > ω_max`**. `M` is
//!   [`CausalityOptions::magnitude_bound`] (1 by default, which holds for every
//!   entry of a passive network), raised to the largest sampled magnitude of
//!   the entry if that is greater. No estimate is valid for arbitrary
//!   out-of-band behaviour. Under the assumption this term is a bound, up to
//!   quadrature and rounding error.
//! * **Discretization.** `H` is known only at the samples. The integral is
//!   evaluated with a piecewise cubic (Hermite, three-point slopes)
//!   interpolant. The term reported is the same integral of the magnitude of
//!   its difference from the piecewise linear interpolant. This is an **estimate, not a bound**. It assumes the samples resolve the
//!   response: data whose features or phase rotation fall between samples
//!   cannot be judged by this or any other sampled test. A small allowance for
//!   rounding is included in this term.
//!
//! A residual that is not significant does not prove the data causal. It means
//! that this band and grid cannot tell. In particular, an advance smaller than
//! the delay already present in an entry leaves it causal.
//!
//! # Grids
//!
//! * **Spacing** may be non-uniform. Wide spacing raises the discretization
//!   term, and a grid with no samples near a Chebyshev point raises the
//!   truncation term.
//! * **Order** is free. Samples are sorted internally and reported in the order
//!   of the input.
//! * **Repeated frequencies** are an error
//!   ([`CausalityError::RepeatedFrequency`]).
//! * **Nearly repeated frequencies**, closer than [`MIN_RELATIVE_SPACING`]
//!   times the larger of the two, are an error
//!   ([`CausalityError::UnresolvedFrequencies`]): the arithmetic cannot resolve
//!   the interval between them.
//! * **No 0 Hz sample** is accepted. The interpolants cross the gap from
//!   `H(ω_min)*` to `H(ω_min)`, so a wide gap relative to the variation of `H`
//!   raises the discretization term. The same resolution assumption applies.
//! * **Too few samples** (fewer than the number of subtractions, or than 3) is
//!   an error ([`CausalityError::TooFewSamples`]).
//!
//! # Samples that cannot be tested
//!
//! [`CausalityReport::residual`] is `None` at a subtraction frequency, where
//! `r` is zero by construction, and at the highest frequency, where the
//! truncation bound diverges. To test those, run again with a different number
//! of subtractions or a wider band. These are the only exclusions: a residual
//! or estimate that is not a finite number is an error
//! ([`CausalityError::NotFinite`]).
//!
//! # Cost
//!
//! Work grows with the square of the sample count, times the number of entries.
//!
//! ```
//! use sparam::causality::{kramers_kronig_residual, CausalityOptions};
//! use sparam::network::{Complex, ComplexMatrix, Network};
//!
//! let frequencies: Vec<f64> = (0..=100).map(|i| i as f64 * 1e8).collect();
//! let delay = 1e-10;
//! let matrices = frequencies
//!     .iter()
//!     .map(|f| {
//!         let h = Complex::from_polar(1.0, -std::f64::consts::TAU * f * delay);
//!         ComplexMatrix::from_element(1, 1, h)
//!     })
//!     .collect();
//! let network = Network::new(frequencies, vec![50.0], matrices).unwrap();
//! let report = kramers_kronig_residual(&network, &CausalityOptions::default()).unwrap();
//! assert_eq!(report.significant_count(), 0);
//! ```

use std::f64::consts::PI;
use std::fmt;

use crate::network::{Complex, Network};

const ZERO: Complex<f64> = Complex::new(0.0, 0.0);

/// Largest accepted [`CausalityOptions::subtractions`].
pub const MAX_SUBTRACTIONS: usize = 16;

/// Smallest accepted gap between two sample frequencies, relative to the larger
/// of the two.
pub const MIN_RELATIVE_SPACING: f64 = 1e-9;

/// Rounding allowance relative to the magnitude bound and the interpolation
/// gain of `L`.
const ROUNDING: f64 = 1e-11;

/// Eight-point Gauss-Legendre rule on `[−1, 1]`: positive nodes and weights.
const GAUSS: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// Settings of [`kramers_kronig_residual`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CausalityOptions {
    /// Number `q` of subtraction frequencies counted over positive and negative
    /// frequencies: even, from 2 to [`MAX_SUBTRACTIONS`]. More subtractions
    /// lower the truncation term and use more samples, which are then not
    /// tested. Default 8.
    pub subtractions: usize,
    /// Assumed bound `M` on `|S_ij|` above the highest sample: finite and
    /// positive. Default 1. See the module documentation.
    pub magnitude_bound: f64,
}

impl Default for CausalityOptions {
    fn default() -> Self {
        Self {
            subtractions: 8,
            magnitude_bound: 1.0,
        }
    }
}

/// Why a residual could not be computed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CausalityError {
    /// The network has fewer samples than the check needs.
    TooFewSamples {
        /// Samples needed: the number of subtractions, and at least 3.
        needed: usize,
        /// Samples the network has.
        actual: usize,
    },
    /// Two samples have the same frequency.
    RepeatedFrequency {
        /// 0-based index of the first of the two samples.
        first: usize,
        /// 0-based index of the second.
        second: usize,
    },
    /// Two samples are closer than [`MIN_RELATIVE_SPACING`] allows.
    UnresolvedFrequencies {
        /// 0-based index of the first of the two samples.
        first: usize,
        /// 0-based index of the second.
        second: usize,
    },
    /// The arithmetic gave a residual or estimate that is not finite, e.g.
    /// through overflow on extreme sample values or magnitude bounds.
    NotFinite {
        /// 0-based index of the sample.
        sample: usize,
        /// 0-based row of the entry.
        row: usize,
        /// 0-based column of the entry.
        column: usize,
    },
    /// [`CausalityOptions::subtractions`] is odd or out of range.
    Subtractions {
        /// The offending value.
        value: usize,
    },
    /// [`CausalityOptions::magnitude_bound`] is not finite and positive.
    MagnitudeBound {
        /// The offending value.
        value: f64,
    },
}

impl fmt::Display for CausalityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewSamples { needed, actual } => write!(
                f,
                "the causality check needs at least {needed} frequency samples, but received {actual}"
            ),
            Self::RepeatedFrequency { first, second } => {
                write!(f, "frequency samples {first} and {second} are equal")
            }
            Self::UnresolvedFrequencies { first, second } => write!(
                f,
                "frequency samples {first} and {second} are too close to resolve"
            ),
            Self::NotFinite {
                sample,
                row,
                column,
            } => write!(
                f,
                "the causality residual of entry ({row}, {column}) at sample {sample} is not finite"
            ),
            Self::Subtractions { value } => write!(
                f,
                "the number of subtractions must be even, from 2 to {MAX_SUBTRACTIONS}: {value}"
            ),
            Self::MagnitudeBound { value } => write!(
                f,
                "the magnitude bound must be finite and positive: {value}"
            ),
        }
    }
}

impl std::error::Error for CausalityError {}

/// The residual of one scattering entry at one frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CausalityResidual {
    /// `r(ω)`: the sample minus what the dispersion relation predicts.
    pub residual: Complex<f64>,
    /// Bound on the effect of the unsampled band above the highest frequency.
    pub truncation: f64,
    /// Estimate of the interpolation and rounding error.
    pub discretization: f64,
}

impl CausalityResidual {
    /// Total error estimate, `truncation + discretization`.
    pub fn estimate(&self) -> f64 {
        self.truncation + self.discretization
    }

    /// Whether `|residual|` exceeds [`Self::estimate`], i.e. flags a causality
    /// violation.
    pub fn is_significant(&self) -> bool {
        self.residual.norm() > self.estimate()
    }
}

/// Result of [`kramers_kronig_residual`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausalityReport {
    ports: usize,
    samples: usize,
    subtraction_samples: Vec<usize>,
    residuals: Vec<Option<CausalityResidual>>,
}

impl CausalityReport {
    /// Number of ports.
    pub fn port_count(&self) -> usize {
        self.ports
    }

    /// Number of frequency samples, in the order of the network.
    pub fn sample_count(&self) -> usize {
        self.samples
    }

    /// Indices of the samples used as positive subtraction frequencies, in
    /// ascending frequency order.
    pub fn subtraction_samples(&self) -> &[usize] {
        &self.subtraction_samples
    }

    /// The residual of entry `(row, column)` at `sample`. `None` if the sample
    /// cannot be tested (see the module documentation) or an index is out of
    /// range.
    pub fn residual(&self, sample: usize, row: usize, column: usize) -> Option<CausalityResidual> {
        if sample >= self.samples || row >= self.ports || column >= self.ports {
            return None;
        }
        self.residuals[(sample * self.ports + row) * self.ports + column]
    }

    /// Number of (sample, entry) pairs whose residual is significant.
    pub fn significant_count(&self) -> usize {
        self.residuals
            .iter()
            .flatten()
            .filter(|r| r.is_significant())
            .count()
    }

    /// The tested `(sample, row, column)` with the largest ratio of
    /// `|residual|` to estimate, and its residual. A ratio above 1 is
    /// significant. `None` if nothing could be tested.
    pub fn worst(&self) -> Option<(usize, usize, usize, CausalityResidual)> {
        let ratio = |r: &CausalityResidual| r.residual.norm() / r.estimate();
        let (index, residual) = self
            .residuals
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.map(|r| (i, r)))
            .max_by(|a, b| ratio(&a.1).total_cmp(&ratio(&b.1)))?;
        let entries = self.ports * self.ports;
        let entry = index % entries;
        Some((
            index / entries,
            entry / self.ports,
            entry % self.ports,
            residual,
        ))
    }
}

/// The Kramers-Kronig residual of every scattering entry of `network` at every
/// testable frequency, with its truncation and discretization estimates. The
/// method, its assumption and the grid rules are in the
/// [module documentation](self). The result is deterministic.
pub fn kramers_kronig_residual(
    network: &Network,
    options: &CausalityOptions,
) -> Result<CausalityReport, CausalityError> {
    let q = options.subtractions;
    if !(2..=MAX_SUBTRACTIONS).contains(&q) || !q.is_multiple_of(2) {
        return Err(CausalityError::Subtractions { value: q });
    }
    let bound = options.magnitude_bound;
    if !bound.is_finite() || bound <= 0.0 {
        return Err(CausalityError::MagnitudeBound { value: bound });
    }
    let samples = network.sample_count();
    // Three, so that one positive sample below the top exists beside 0 Hz.
    let needed = q.max(3);
    if samples < needed {
        return Err(CausalityError::TooFewSamples {
            needed,
            actual: samples,
        });
    }
    let frequencies = network.frequencies();
    // `order[i]` is the input index of the `i`-th lowest frequency.
    let mut order: Vec<usize> = (0..samples).collect();
    order.sort_by(|&a, &b| frequencies[a].total_cmp(&frequencies[b]));
    for pair in order.windows(2) {
        // `==` so that 0.0 and −0.0 count as equal.
        if frequencies[pair[0]] == frequencies[pair[1]] {
            return Err(CausalityError::RepeatedFrequency {
                first: pair[0].min(pair[1]),
                second: pair[0].max(pair[1]),
            });
        }
    }

    // The relation does not depend on the frequency unit: the band is [−1, 1].
    let top = frequencies[order[samples - 1]];
    let x: Vec<f64> = order.iter().map(|&i| frequencies[i] / top).collect();
    // Checked after scaling, which can itself merge neighbouring frequencies.
    // The gap across 0 Hz to the mirrored samples is never relatively small.
    for (pair, scaled) in order.windows(2).zip(x.windows(2)) {
        if scaled[1] - scaled[0] <= MIN_RELATIVE_SPACING * scaled[1] {
            return Err(CausalityError::UnresolvedFrequencies {
                first: pair[0].min(pair[1]),
                second: pair[0].max(pair[1]),
            });
        }
    }
    let nodes = subtraction_nodes(&x, q / 2);
    let grid = Grid::new(&x);

    let ports = network.port_count();
    let mut residuals = vec![None; samples * ports * ports];
    let tested: Vec<Tested> = (0..samples - 1)
        .filter(|i| !nodes.contains(i))
        .map(|i| Tested::new(i, &x, &nodes))
        .collect();

    for row in 0..ports {
        for column in 0..ports {
            let values: Vec<Complex<f64>> = order
                .iter()
                .map(|&i| network.matrices()[i][(row, column)])
                .collect();
            let magnitude = values.iter().map(|v| v.norm()).fold(bound, f64::max);
            let entry = Entry::new(&grid, &x, &nodes, &values);
            for point in &tested {
                let residual = entry.residual(&grid, point, magnitude);
                let sample = order[point.index];
                if !(residual.residual.re.is_finite()
                    && residual.residual.im.is_finite()
                    && residual.estimate().is_finite())
                {
                    return Err(CausalityError::NotFinite {
                        sample,
                        row,
                        column,
                    });
                }
                residuals[(sample * ports + row) * ports + column] = Some(residual);
            }
        }
    }

    Ok(CausalityReport {
        ports,
        samples,
        subtraction_samples: nodes.iter().map(|&i| order[i]).collect(),
        residuals,
    })
}

/// The `count` positive samples below the top nearest to the Chebyshev points
/// `cos((2k − 1)·π/(4·count))`, as ascending indices into `x`.
fn subtraction_nodes(x: &[f64], count: usize) -> Vec<usize> {
    let mut nodes: Vec<usize> = Vec::with_capacity(count);
    for k in 0..count {
        let target = ((2 * k + 1) as f64 * PI / (4 * count) as f64).cos();
        let nearest = (0..x.len() - 1)
            .filter(|&i| x[i] > 0.0 && !nodes.contains(&i))
            .min_by(|&a, &b| (x[a] - target).abs().total_cmp(&(x[b] - target).abs()));
        // The minimum sample count leaves `count` positive samples below the top.
        nodes.extend(nearest);
    }
    nodes.sort_unstable();
    nodes
}

/// Gauss points and weights of `[a, b]`.
fn gauss(a: f64, b: f64) -> impl Iterator<Item = (f64, f64)> {
    let middle = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    GAUSS.iter().flat_map(move |&(node, weight)| {
        [
            (middle - half * node, half * weight),
            (middle + half * node, half * weight),
        ]
    })
}

/// The samples mirrored to negative frequencies, and the quadrature points of
/// every interval between them.
struct Grid {
    knots: Vec<f64>,
    /// `(interval, position, weight)`.
    points: Vec<(usize, f64, f64)>,
}

impl Grid {
    fn new(x: &[f64]) -> Self {
        let knots: Vec<f64> = x
            .iter()
            .rev()
            .filter(|&&v| v > 0.0)
            .map(|&v| -v)
            .chain(x.iter().copied())
            .collect();
        let points = knots
            .windows(2)
            .enumerate()
            .flat_map(|(i, w)| gauss(w[0], w[1]).map(move |(p, weight)| (i, p, weight)))
            .collect();
        Self { knots, points }
    }
}

/// What depends on a tested frequency but not on the matrix entry.
struct Tested {
    /// Index into the sorted samples.
    index: usize,
    at: f64,
    /// `Π(ω)`.
    product: f64,
    /// Lagrange weights `ℓ_k(ω)` of the positive and the negative node `k`.
    basis: Vec<(f64, f64)>,
    /// `|Π(ω)|/π · ∫_{|ω'|>1} dω' / (|Π(ω')|·|ω − ω'|)`.
    tail: f64,
}

impl Tested {
    fn new(index: usize, x: &[f64], nodes: &[usize]) -> Self {
        let at = x[index];
        let all: Vec<f64> = nodes.iter().flat_map(|&i| [x[i], -x[i]]).collect();
        let product: f64 = all.iter().map(|a| at - a).product();
        let weight = |k: usize| -> f64 {
            all.iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, a)| (at - a) / (all[k] - a))
                .product()
        };
        let basis = (0..nodes.len())
            .map(|k| (weight(2 * k), weight(2 * k + 1)))
            .collect();

        // With t = 1/ω'², the two tails become
        // ∫₀¹ t^(m−2) / Π_i (1 − n_i·t) dt over n = {ω², ω_k²}, m = |n|.
        let squares: Vec<f64> = std::iter::once(at * at)
            .chain(nodes.iter().map(|&i| x[i] * x[i]))
            .collect();
        let nearest = 1.0 - squares.iter().copied().fold(0.0, f64::max);
        let integrand = |t: f64| {
            t.powi(squares.len() as i32 - 2) / squares.iter().map(|n| 1.0 - n * t).product::<f64>()
        };
        // Panels halve towards t = 1 until they are narrower than the distance
        // to the nearest pole.
        let mut integral = 0.0;
        let mut start = 0.0;
        let mut width = 0.5;
        while width > 0.5 * nearest && width > f64::EPSILON {
            integral += gauss(start, start + width)
                .map(|(t, w)| w * integrand(t))
                .sum::<f64>();
            start += width;
            width *= 0.5;
        }
        integral += gauss(start, 1.0)
            .map(|(t, w)| w * integrand(t))
            .sum::<f64>();

        Self {
            index,
            at,
            product,
            basis,
            tail: product.abs() * integral / PI,
        }
    }
}

/// One scattering entry, ready to be integrated.
struct Entry<'a> {
    values: &'a [Complex<f64>],
    /// Positive subtraction frequencies and their values.
    nodes: Vec<(f64, Complex<f64>)>,
    /// `c_k` of `L/Π = Σ c_k/(ω − ω_k)`, with `ω_k`.
    poles: Vec<(f64, Complex<f64>)>,
    /// `G = (H − L)/Π` at the quadrature points, cubic and linear `H`.
    cubic: Vec<Complex<f64>>,
    linear: Vec<Complex<f64>>,
}

impl<'a> Entry<'a> {
    fn new(grid: &Grid, x: &[f64], nodes: &[usize], values: &'a [Complex<f64>]) -> Self {
        let knots = &grid.knots;
        let negative = knots.len() - x.len();
        let mirrored: Vec<Complex<f64>> = (0..knots.len())
            .map(|i| {
                if i < negative {
                    values[x.len() - 1 - i].conj()
                } else {
                    values[i - negative]
                }
            })
            .collect();
        let slopes = slopes(knots, &mirrored);

        let all: Vec<(f64, Complex<f64>)> = nodes
            .iter()
            .flat_map(|&i| [(x[i], values[i]), (-x[i], values[i].conj())])
            .collect();
        let poles: Vec<(f64, Complex<f64>)> = all
            .iter()
            .enumerate()
            .map(|(k, &(a, value))| {
                let derivative: f64 = all
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .map(|(_, &(b, _))| a - b)
                    .product();
                (a, value / derivative)
            })
            .collect();

        let mut cubic = Vec::with_capacity(grid.points.len());
        let mut linear = Vec::with_capacity(grid.points.len());
        for &(i, p, _) in &grid.points {
            let h = knots[i + 1] - knots[i];
            let t = (p - knots[i]) / h;
            let (a, b) = (mirrored[i], mirrored[i + 1]);
            let line = a + (b - a) * t;
            // Hermite cubic written as the line plus its correction.
            let bend = (slopes[i] * h - (b - a)) * (t * (1.0 - t) * (1.0 - t))
                - (slopes[i + 1] * h - (b - a)) * (t * t * (1.0 - t));
            let product: f64 = all.iter().map(|&(a, _)| p - a).product();
            // L(p) = Π(p)·Σ c_k/(p − ω_k).
            let ratio = poles.iter().fold(ZERO, |sum, &(a, c)| sum + c / (p - a));
            linear.push(line / product - ratio);
            cubic.push((line + bend) / product - ratio);
        }

        Self {
            values,
            nodes: nodes.iter().map(|&i| (x[i], values[i])).collect(),
            poles,
            cubic,
            linear,
        }
    }

    fn residual(&self, grid: &Grid, point: &Tested, magnitude: f64) -> CausalityResidual {
        let at = point.at;
        let (mut interpolant, mut gain) = (ZERO, 0.0);
        for (&(_, value), &(plus, minus)) in self.nodes.iter().zip(&point.basis) {
            interpolant += value * plus + value.conj() * minus;
            gain += plus.abs() + minus.abs();
        }
        let difference = self.values[point.index] - interpolant;
        let here = difference / point.product;

        // PV∫ G/(ω − ω') = ∫ (G − G(ω))/(ω − ω') + G(ω)·ln((1 + ω)/(1 − ω)).
        let log = ((1.0 + at) / (1.0 - at)).ln();
        // Both interpolants equal the samples, so their difference vanishes at
        // ω and |ΔG|/|ω − ω'| needs no principal value. Summing magnitudes
        // keeps errors of opposite sign from cancelling in the estimate.
        let (mut cubic, mut spread) = (here * log, 0.0);
        for ((&(_, p, weight), &c), &l) in grid.points.iter().zip(&self.cubic).zip(&self.linear) {
            let kernel = weight / (at - p);
            cubic += (c - here) * kernel;
            spread += (c - l).norm() * kernel.abs();
        }

        // The known polynomial part above the band:
        // ∫_{|ω'|>1} dω' / ((ω' − a)·(ω − ω')) = (ln((1+a)/(1−a)) − log)/(ω − a).
        let outside = self.poles.iter().fold(ZERO, |sum, &(a, c)| {
            sum + c * ((((1.0 + a) / (1.0 - a)).ln() - log) / (at - a))
        });

        let scale = Complex::new(0.0, -point.product / PI);
        let residual = difference - (cubic - outside) * scale;
        let truncation = magnitude * point.tail;
        let discretization = spread * scale.norm() + ROUNDING * magnitude * (1.0 + gain);
        CausalityResidual {
            residual,
            truncation,
            discretization,
        }
    }
}

/// Second-order derivative estimates on a non-uniform grid of at least three
/// knots.
fn slopes(x: &[f64], y: &[Complex<f64>]) -> Vec<Complex<f64>> {
    let n = x.len();
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let secant: Vec<Complex<f64>> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    let end = |near: usize, far: usize| {
        (secant[near] * (2.0 * h[near] + h[far]) - secant[far] * h[near]) / (h[near] + h[far])
    };
    (0..n)
        .map(|i| {
            if i == 0 {
                end(0, 1)
            } else if i == n - 1 {
                end(n - 2, n - 3)
            } else {
                (secant[i - 1] * h[i] + secant[i] * h[i - 1]) / (h[i - 1] + h[i])
            }
        })
        .collect()
}
