//! Unwrapped phase, group delay, and band-limited impulse, step and TDR
//! responses of a sampled [`Network`].
//!
//! Every query takes one matrix entry `(i, j)`, or one port, of a `Network`
//! and needs strictly increasing frequencies, which [`Network::new`] does not
//! require. Ports are 0-based and indexed (response, excitation) as in
//! [`crate::network`].
//!
//! # Phase and group delay
//!
//! [`Network::unwrapped_phase`] is `arg S_ij` in radians, starting from the
//! principal value in `(−π, π]`. Each following sample adds the phase step to
//! it, taken in `[−π, π]`. **This assumes that the true phase changes by less
//! than π between adjacent samples**, which for a delay `τ` means a spacing
//! below `1/(2τ)`. A coarser sweep aliases and nothing in the data can show it.
//!
//! [`Network::group_delay`] is `τ_g = −(1/2π)·d(arg S_ij)/df` in seconds.
//! Inside the sweep the derivative is the second-order three-point finite
//! difference for non-uniform spacing. The first and last sample take the
//! two-point difference to their neighbour, which is only first order. This is
//! what `scikit-rf` 2.3.0 does.
//!
//! Where `S_ij == 0` the phase is undefined: both queries return `None` there,
//! and unwrapping starts again from the principal value at the next non-zero
//! sample. Group delay is also `None` where a phase step it is formed from
//! touches such a zero.
//!
//! # Time-domain responses
//!
//! The frequency grid must be uniform, `f_m = m·Δf` for `m = 0..M`, to within
//! [`GRID_TOLERANCE`] of a step. The negative frequencies are the conjugates,
//! `X(−f) = X(f)*`, so the response is real. With `L = 2M − 1` and the window
//! `w_m`,
//!
//! ```text
//! h_k = (1/L)·[ w_0·Re X_0 + 2·Σ_{m=1}^{M−1} w_m·Re( X_m·e^{+j2πmk/L} ) ]
//! t_k = k·Δt,   k = −(M−1) .. M−1,   Δt = 1/(L·Δf)
//! ```
//!
//! The imaginary part of the DC sample has no place in a real response; it is
//! dropped and reported as [`TimeResponse::discarded_dc_imaginary`].
//!
//! **Amplitude.** `h_k` is dimensionless, the weight of one time step, not a
//! density per second: the `h_k` of one period sum to `w_0·Re X_0`, and `w_0`
//! is 1 for every [`Window`]. Nothing is normalised for the window, which
//! lowers and widens peaks. Divide by `Δt` for a density.
//!
//! **Step response.** The cumulative trapezoidal sum of `h`, starting at zero
//! at the earliest time: `u_0 = 0`, `u_k = u_{k−1} + (h_{k−1} + h_k)/2`.
//!
//! **Period.** The response of a sampled spectrum repeats every `L·Δt = 1/Δf`.
//! Energy before `t = 0` is shown at negative times, and so is anything that
//! arrives later than half a period: check that the delays of interest are
//! well below `1/(2Δf)`.
//!
//! These are the conventions of `scikit-rf`'s `impulse_response` and
//! `step_response` with `pad = 0` on a grid that starts at DC.
//!
//! # Missing DC
//!
//! A grid that starts above DC is [`TimeDomainError::MissingDc`] unless
//! [`DcHandling::Extrapolate`] is asked for. The gap below the first sample
//! must then be a whole number `n` of steps. The `n` missing samples are
//! fitted to the lowest two measured ones with the symmetry of a real system:
//! `Re X = a + b·f²` and `Im X = c·f + d·f³`, so the DC value `a` is real. What
//! was filled in is reported as [`TimeResponse::extrapolation`]. It is a
//! guess: it amplifies noise by about `n/2` and says nothing about what the
//! network does below the measured band.
//!
//! # TDR impedance
//!
//! [`Network::tdr_impedance`] turns the step response `ρ(t)` of `S_ii` into
//! `Z(t) = Z0_i·(1 + ρ)/(1 − ρ)`. This is the uncorrected TDR profile.
//! Multiple reflections are not de-embedded, so only the first discontinuity
//! reads as the true impedance. Where `1 − ρ ≤` [`NEAR_OPEN_MARGIN`] the
//! impedance is `None` and [`TdrProfile::near_open`] says so. `ρ < −1`, from
//! ringing or non-passive data, gives the negative value of the formula.
//!
//! For a mixed-mode profile, apply [`Network::to_mixed_mode_n`] first and pass
//! the index of the differential or common-mode port; its reference is used.
//!
//! # References
//!
//! * A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*,
//!   3rd ed. Pearson, 2010, chapters 8 and 10 (DFT and windows).
//! * Hewlett-Packard Application Note 1304-2, *Time Domain Reflectometry
//!   Theory* (TDR impedance).

use std::f64::consts::{PI, TAU};
use std::fmt;

use rustfft::FftPlannerScalar;

use crate::network::{Complex, Network};

/// Largest departure of a sample from the uniform grid, in grid steps.
pub const GRID_TOLERANCE: f64 = 1e-6;

/// Most frequency samples of a time-domain grid, filled DC gap included. A
/// response has at most `2·MAX_GRID_SAMPLES − 1` points.
pub const MAX_GRID_SAMPLES: usize = 65_536;

/// A TDR impedance is not reported where `1 − ρ` is at or below this, that is
/// above about `2·10⁶` times the reference.
pub const NEAR_OPEN_MARGIN: f64 = 1e-6;

/// Largest Kaiser `β`. `I0(β)` overflows a little above 700.
pub const MAX_KAISER_BETA: f64 = 700.0;

/// The frequency window of a time-domain response: the falling half of a
/// window of length `2M` over the samples `m = 0..M`, 1 at DC.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Window {
    /// `w_m = 1`.
    None,
    /// `w_m = 0.5 + 0.5·cos(π·m/M)`.
    Hann,
    /// `w_m = 0.54 + 0.46·cos(π·m/M)`.
    #[default]
    Hamming,
    /// `w_m = I0(β·√(1 − (m/M)²)) / I0(β)`, `0 ≤ β ≤` [`MAX_KAISER_BETA`].
    Kaiser(f64),
}

/// What to do when the grid does not start at DC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DcHandling {
    /// Fail with [`TimeDomainError::MissingDc`].
    #[default]
    Require,
    /// Fill the gap as described in the [module documentation](self).
    Extrapolate,
}

/// Choices of a time-domain response. The default is a Hamming window on a
/// grid that starts at DC.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TimeOptions {
    /// Frequency window.
    pub window: Window,
    /// Treatment of a missing DC sample.
    pub dc: DcHandling,
}

/// What [`DcHandling::Extrapolate`] filled in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DcExtrapolation {
    /// Samples added below the first measured one, DC included.
    pub samples: usize,
    /// The extrapolated, real value at DC.
    pub dc_value: f64,
}

/// An impulse or step response.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeResponse {
    /// `Δt` in seconds.
    pub time_step: f64,
    /// Time of each value in seconds, from negative to positive, 0 in the
    /// middle.
    pub time: Vec<f64>,
    /// The dimensionless response, as long as `time`.
    pub values: Vec<f64>,
    /// `None` if the grid was measured down to DC.
    pub extrapolation: Option<DcExtrapolation>,
    /// Imaginary part of a measured DC sample, which was dropped; 0 if DC was
    /// extrapolated.
    pub discarded_dc_imaginary: f64,
}

/// The samples of a TDR profile that have no impedance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NearOpen {
    /// Index of the earliest such sample.
    pub first_sample: usize,
    /// How many there are.
    pub count: usize,
}

/// A reflection TDR profile.
#[derive(Debug, Clone, PartialEq)]
pub struct TdrProfile {
    /// The step response `ρ(t)` of the port's reflection.
    pub reflection: TimeResponse,
    /// `Z(t)` in ohms at `reflection.time`, `None` near `ρ = 1` and above.
    pub impedance: Vec<Option<f64>>,
    /// Present if any impedance is `None`.
    pub near_open: Option<NearOpen>,
}

/// Why a phase or time-domain query failed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TimeDomainError {
    /// A port index is not smaller than the port count.
    PortIndex {
        /// The offending 0-based index.
        port: usize,
        /// Number of ports.
        port_count: usize,
    },
    /// The query needs at least two frequency samples.
    TooFewSamples,
    /// Frequencies are not strictly increasing.
    FrequencyOrder {
        /// First sample that is not above the one before it.
        sample: usize,
    },
    /// The grid is not uniform.
    NonUniform {
        /// First sample off the grid.
        sample: usize,
    },
    /// The grid starts above DC and no extrapolation was asked for.
    MissingDc {
        /// Lowest sampled frequency in hertz.
        lowest: f64,
    },
    /// The gap below the first sample is not a whole number of steps.
    DcGap {
        /// Lowest sampled frequency in hertz.
        lowest: f64,
        /// Mean grid step in hertz.
        step: f64,
    },
    /// The grid, filled DC gap included, exceeds [`MAX_GRID_SAMPLES`].
    TooLong,
    /// A Kaiser `β` is not in `0..=`[`MAX_KAISER_BETA`].
    KaiserBeta {
        /// The offending value.
        beta: f64,
    },
    /// A result is outside the finite `f64` range.
    NonFiniteResult,
}

impl fmt::Display for TimeDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PortIndex { port, port_count } => write!(
                f,
                "port index {port} is out of range for {port_count} port(s)"
            ),
            Self::TooFewSamples => write!(f, "at least two frequency samples are needed"),
            Self::FrequencyOrder { sample } => write!(
                f,
                "frequencies must be strictly increasing at sample {sample}"
            ),
            Self::NonUniform { sample } => write!(
                f,
                "frequency sample {sample} is off the uniform grid; resample the network first"
            ),
            Self::MissingDc { lowest } => write!(
                f,
                "the grid starts at {lowest} Hz, not at DC, and no DC extrapolation was asked for"
            ),
            Self::DcGap { lowest, step } => write!(
                f,
                "the gap from DC to {lowest} Hz is not a whole number of {step} Hz steps"
            ),
            Self::TooLong => write!(
                f,
                "the grid needs more than {MAX_GRID_SAMPLES} frequency samples"
            ),
            Self::KaiserBeta { beta } => {
                write!(f, "Kaiser beta must be from 0 to {MAX_KAISER_BETA}: {beta}")
            }
            Self::NonFiniteResult => write!(f, "a result is outside the finite f64 range"),
        }
    }
}

impl std::error::Error for TimeDomainError {}

/// Entry `(i, j)` at every sample, after the checks every query shares.
fn entry(network: &Network, i: usize, j: usize) -> Result<Vec<Complex<f64>>, TimeDomainError> {
    let port_count = network.port_count();
    if let Some(port) = [i, j].into_iter().find(|&port| port >= port_count) {
        return Err(TimeDomainError::PortIndex { port, port_count });
    }
    if let Some(sample) = network.frequencies().windows(2).position(|f| f[1] <= f[0]) {
        return Err(TimeDomainError::FrequencyOrder { sample: sample + 1 });
    }
    Ok(network.matrices().iter().map(|m| m[(i, j)]).collect())
}

/// The phase step from `a` to `b` in `[−π, π]`, `None` if either is zero.
fn phase_step(a: Complex<f64>, b: Complex<f64>) -> Option<f64> {
    let zero = Complex::new(0.0, 0.0);
    if a == zero || b == zero {
        return None;
    }
    let step = b.arg() - a.arg();
    Some(if step > PI {
        step - TAU
    } else if step < -PI {
        step + TAU
    } else {
        step
    })
}

/// The derivative at each sample from the interval widths `h` and the phase
/// steps over them.
fn derivative(h: &[f64], steps: &[Option<f64>]) -> Vec<Option<f64>> {
    let slope = |k: usize| steps[k].map(|step| step / h[k]);
    let last = h.len() - 1;
    (0..=h.len())
        .map(|k| {
            if k == 0 {
                return slope(0);
            }
            if k > last {
                return slope(last);
            }
            let (m, n) = (slope(k - 1)?, slope(k)?);
            // Weighted as a correction of `m`, so that equal slopes are
            // returned exactly.
            Some(m + (n - m) * (h[k - 1] / (h[k - 1] + h[k])))
        })
        .collect()
}

/// Modified Bessel function of the first kind, order zero, by its power
/// series. Every term is positive.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut term, mut sum, mut k) = (1.0, 1.0, 0.0);
    while term > sum * f64::EPSILON {
        k += 1.0;
        term *= quarter / (k * k);
        sum += term;
    }
    sum
}

impl Window {
    fn weights(self, samples: usize) -> Result<Vec<f64>, TimeDomainError> {
        if let Self::Kaiser(beta) = self {
            if !(0.0..=MAX_KAISER_BETA).contains(&beta) {
                return Err(TimeDomainError::KaiserBeta { beta });
            }
        }
        Ok((0..samples)
            .map(|m| {
                let x = m as f64 / samples as f64;
                match self {
                    Self::None => 1.0,
                    Self::Hann => 0.5 + 0.5 * (PI * x).cos(),
                    Self::Hamming => 0.54 + 0.46 * (PI * x).cos(),
                    Self::Kaiser(beta) => bessel_i0(beta * (1.0 - x * x).sqrt()) / bessel_i0(beta),
                }
            })
            .collect())
    }
}

/// The steps between DC and the first sample of a uniform grid.
fn dc_gap(frequencies: &[f64], dc: DcHandling) -> Result<usize, TimeDomainError> {
    let samples = frequencies.len();
    if samples < 2 {
        return Err(TimeDomainError::TooFewSamples);
    }
    let (lowest, highest) = (frequencies[0], frequencies[samples - 1]);
    let step = (highest - lowest) / (samples - 1) as f64;
    if let Some(sample) = frequencies
        .iter()
        .enumerate()
        .position(|(m, &f)| ((f - lowest) / step - m as f64).abs() > GRID_TOLERANCE)
    {
        return Err(TimeDomainError::NonUniform { sample });
    }
    let gap = lowest / step;
    if lowest != 0.0 && dc == DcHandling::Require {
        return Err(TimeDomainError::MissingDc { lowest });
    }
    // Checked before the conversion to an integer and before any allocation.
    if samples > MAX_GRID_SAMPLES || gap.round() > (MAX_GRID_SAMPLES - samples) as f64 {
        return Err(TimeDomainError::TooLong);
    }
    if (gap - gap.round()).abs() > GRID_TOLERANCE || (lowest != 0.0 && gap.round() == 0.0) {
        return Err(TimeDomainError::DcGap { lowest, step });
    }
    Ok(gap.round() as usize)
}

/// The `gap` samples below a measured pair, at 0, 1, … grid steps.
fn extrapolate(first: Complex<f64>, second: Complex<f64>, gap: usize) -> Vec<Complex<f64>> {
    // In units of the second sample's frequency, the first is at `r`.
    let top = (gap + 1) as f64;
    let r = gap as f64 / top;
    // `a + b·x²` through `(r, u)` and `(1, v)`.
    let even = |u: f64, v: f64, x: f64| {
        let b = (v - u) / (1.0 - r * r);
        v - b * (1.0 - x * x)
    };
    (0..gap)
        .map(|m| {
            let x = m as f64 / top;
            Complex::new(
                even(first.re, second.re, x),
                x * even(first.im / r, second.im, x),
            )
        })
        .collect()
}

impl Network {
    /// The unwrapped phase of `S_ij` in radians at every sample, `None` where
    /// the entry is zero; see the [module documentation](crate::time_domain).
    pub fn unwrapped_phase(&self, i: usize, j: usize) -> Result<Vec<Option<f64>>, TimeDomainError> {
        let values = entry(self, i, j)?;
        let mut previous: Option<(Complex<f64>, f64)> = None;
        Ok(values
            .into_iter()
            .map(|value| {
                let phase = (value != Complex::new(0.0, 0.0)).then(|| match previous {
                    Some((before, phase)) => {
                        phase_step(before, value).map_or(value.arg(), |step| phase + step)
                    }
                    None => value.arg(),
                });
                previous = phase.map(|phase| (value, phase));
                phase
            })
            .collect())
    }

    /// The group delay of `S_ij` in seconds at every sample, `None` where the
    /// phase is undefined; see the [module documentation](crate::time_domain).
    pub fn group_delay(&self, i: usize, j: usize) -> Result<Vec<Option<f64>>, TimeDomainError> {
        let values = entry(self, i, j)?;
        if values.len() < 2 {
            return Err(TimeDomainError::TooFewSamples);
        }
        let h: Vec<_> = self.frequencies().windows(2).map(|f| f[1] - f[0]).collect();
        let steps: Vec<_> = values.windows(2).map(|v| phase_step(v[0], v[1])).collect();
        derivative(&h, &steps)
            .into_iter()
            .map(|slope| match slope.map(|slope| -slope / TAU) {
                Some(delay) if !delay.is_finite() => Err(TimeDomainError::NonFiniteResult),
                delay => Ok(delay),
            })
            .collect()
    }

    /// The band-limited impulse response of `S_ij`; see the
    /// [module documentation](crate::time_domain).
    pub fn impulse_response(
        &self,
        i: usize,
        j: usize,
        options: &TimeOptions,
    ) -> Result<TimeResponse, TimeDomainError> {
        let measured = entry(self, i, j)?;
        let gap = dc_gap(self.frequencies(), options.dc)?;
        let mut spectrum = extrapolate(measured[0], measured[1], gap);
        let extrapolation = spectrum.first().map(|dc| DcExtrapolation {
            samples: gap,
            dc_value: dc.re,
        });
        spectrum.extend(measured);

        let samples = spectrum.len();
        let length = 2 * samples - 1;
        let highest = self.frequencies()[self.sample_count() - 1];
        let time_step = (samples - 1) as f64 / highest / length as f64;
        let discarded_dc_imaginary = spectrum[0].im;

        let weights = options.window.weights(samples)?;
        let mut buffer = vec![Complex::new(0.0, 0.0); length];
        buffer[0] = Complex::new(spectrum[0].re * weights[0], 0.0);
        for m in 1..samples {
            buffer[m] = spectrum[m] * weights[m];
            buffer[length - m] = buffer[m].conj();
        }
        // The scalar planner gives the same result on every processor.
        FftPlannerScalar::new()
            .plan_fft_inverse(length)
            .process(&mut buffer);
        // Negative times are at the end of the transform.
        buffer.rotate_right(samples - 1);
        let values: Vec<_> = buffer.iter().map(|v| v.re / length as f64).collect();
        let time: Vec<_> = (0..length)
            .map(|k| (k as f64 - (samples - 1) as f64) * time_step)
            .collect();
        if !values.iter().chain(&time).all(|v| v.is_finite()) {
            return Err(TimeDomainError::NonFiniteResult);
        }
        Ok(TimeResponse {
            time_step,
            time,
            values,
            extrapolation,
            discarded_dc_imaginary,
        })
    }

    /// The band-limited step response of `S_ij`; see the
    /// [module documentation](crate::time_domain).
    pub fn step_response(
        &self,
        i: usize,
        j: usize,
        options: &TimeOptions,
    ) -> Result<TimeResponse, TimeDomainError> {
        let mut response = self.impulse_response(i, j, options)?;
        let mut before = std::mem::replace(&mut response.values[0], 0.0);
        let mut sum = 0.0;
        for value in &mut response.values[1..] {
            sum += 0.5 * (before + *value);
            before = *value;
            *value = sum;
        }
        if !response.values.iter().all(|v| v.is_finite()) {
            return Err(TimeDomainError::NonFiniteResult);
        }
        Ok(response)
    }

    /// The uncorrected TDR impedance profile seen at `port`; see the
    /// [module documentation](crate::time_domain).
    pub fn tdr_impedance(
        &self,
        port: usize,
        options: &TimeOptions,
    ) -> Result<TdrProfile, TimeDomainError> {
        let reflection = self.step_response(port, port, options)?;
        let reference = self.reference_impedances()[port];
        let mut near_open: Option<NearOpen> = None;
        let impedance = reflection
            .values
            .iter()
            .enumerate()
            .map(|(sample, &rho)| {
                if 1.0 - rho <= NEAR_OPEN_MARGIN {
                    near_open
                        .get_or_insert(NearOpen {
                            first_sample: sample,
                            count: 0,
                        })
                        .count += 1;
                    return Ok(None);
                }
                let z = reference * ((1.0 + rho) / (1.0 - rho));
                z.is_finite()
                    .then_some(Some(z))
                    .ok_or(TimeDomainError::NonFiniteResult)
            })
            .collect::<Result<_, _>>()?;
        Ok(TdrProfile {
            reflection,
            impedance,
            near_open,
        })
    }
}
