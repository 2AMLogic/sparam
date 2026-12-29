//! Inductor, resonator and transformer figures from sampled one- and two-port
//! data.
//!
//! [`extract`] reports input-impedance figures, described below.
//! [`extract_pi_model`] splits a two-port into the three branches of a Π model:
//!
//! ```text
//!   port 1 o----+----[ R_s + L_s ]----+----o port 2
//!               |                     |
//!          G_p1 ∥ C_p1           G_p2 ∥ C_p2
//!               |                     |
//!              ref                   ref
//! ```
//!
//! # Π branches
//!
//! With currents into the ports, the branches follow from the admittance matrix:
//!
//! ```text
//! R_s + jω L_s   = −1 / Y12
//! G_p1 + jω C_p1 = Y11 + Y12
//! G_p2 + jω C_p2 = Y22 + Y21
//! ```
//!
//! This is the two-port Π equivalent of microwave network theory (Pozar,
//! *Microwave Engineering*, 4th ed., §4.2). It is the topology of the spiral
//! inductor model of C. P. Yue and S. S. Wong, "Physical modeling of spiral
//! inductors on silicon," *IEEE Trans. Electron Devices*, vol. 47, no. 3,
//! pp. 560–568, 2000, reduced to one equivalent `R`, `L` or `G`, `C` pair per
//! branch at each frequency. The elements are apparent values: a capacitance
//! across the series branch makes `L_s` and `R_s` frequency dependent,
//! and an oxide and substrate network appears as a frequency-dependent `G_p`
//! and `C_p`. They are not clamped to be positive.
//!
//! **Nonreciprocal data.** The formulas are applied as written, so the series
//! branch uses `Y12` alone and the second shunt uses `Y21`. Each sample reports
//! `|Y12 − Y21| / max(|Y12|, |Y21|)` as its reciprocity residual; a Π model
//! describes a sample only as well as that residual is small.
//!
//! **Arithmetic.** `Y` is formed exactly from the binary input entries. From
//! `S`, with references `Z1` and `Z2`, `r = Z1/Z2` and
//! `Δ = (1 + S11)(1 + S22) − S12 S21`,
//!
//! ```text
//! Y11 + Y12 = ((1 − S11)(1 + S22) + S12 S21 − 2 S12 √r) / (Z1 Δ)
//! Y22 + Y21 = (((1 + S11)(1 − S22) + S12 S21) r − 2 S21 √r) / (Z1 Δ)
//! ```
//!
//! Each sum is one quotient, with `√r` kept symbolic, and is rounded once, so
//! the two nearly opposite admittances are never rounded apart. Each branch
//! value, including its division by `ω`, is rounded on its own, and the
//! residual and conditioning ratios are scaled exactly first, so a transfer
//! admittance too small for `f64` is still not zero. This removes
//! the cancellation error of the arithmetic, not the sensitivity of a small
//! shunt to errors in `S` itself. A Touchstone file of `Y` or `Z` data is read
//! as `S` and takes this path.
//!
//! **Conditioning.** The metric of shunt 1 is `ω |C_p1| / |Y12|` and that of
//! shunt 2 is `ω |C_p2| / |Y21|`: the size of the shunt susceptance relative to
//! the series admittance it is separated from. A metric below
//! [`PI_CONDITIONING_THRESHOLD`] flags that shunt as ill-conditioned: its
//! capacitance is within a few thousand units in the last place of the
//! cancelling terms and carries no reliable digits. There is no metric at
//! `f = 0` or where `Y12` (or `Y21`) is zero.
//!
//! **Q and resonance.** `Q = Im Z / Re Z` and the self-resonant frequency are
//! as below for three terminations: port 1 with port 2 shorted (`Z = 1/Y11`),
//! port 2 with port 1 shorted (`Z = 1/Y22`), and the balanced drive
//! (`Z = 4 / (Y11 + Y22 − Y12 − Y21)`).
//!
//! **Undefined samples.** `L_s`, `C_p1` and `C_p2` are NaN at `f = 0`; `R_s`,
//! `G_p1` and `G_p2` are not. `R_s` and `L_s` are NaN where `Y12 = 0`. All of a
//! sample is NaN if `Y` does not exist (`Δ = 0`), and a branch value outside
//! the finite `f64` range is NaN.
//!
//! # Input impedance
//!
//! [`extract`] takes its impedance from the drive:
//!
//! | ports | [`Mode`] | impedance |
//! |---|---|---|
//! | 1 | single-ended | `Z11` |
//! | 2 | single-ended, port 2 shorted | `1 / Y11` |
//! | 2 | differential | `4 / (Y11 + Y22 − Y12 − Y21)` |
//!
//! The differential figure is that of a **balanced voltage drive**,
//! `V2 = −V1`, with the differential current `(I1 − I2)/2`. A floating drive,
//! `I2 = −I1`, gives `Z11 + Z22 − Z12 − Z21` instead. The two agree for a
//! network symmetric between its ports and differ otherwise.
//!
//! # Figures
//!
//! `R = Re Z`, `L = Im Z / 2πf` and `Q = Im Z / Re Z`. `L` is the apparent
//! series inductance: it is negative where the device is capacitive.
//!
//! * `Q_max` is the largest `Q` among the samples with `Im Z > 0` and
//!   `Re Z ≥ 0`, and `f_Qmax` its frequency. It is a sample value, not
//!   interpolated. Samples with `Re Z < 0` (not passive) are not candidates.
//! * The self-resonant frequency is the first sign change of `Im Z` from
//!   positive (inductive) to negative (capacitive), interpolated linearly in
//!   frequency between the two samples, or the first sample with `Im Z = 0` in
//!   between. An undefined impedance breaks the bracket. The search resumes
//!   at the next inductive sample.
//!
//! Extraction requires strictly increasing frequencies so each interpolation
//! bracket has a unique lower and upper sample.
//!
//! # Two-winding transformer
//!
//! [`extract_transformer`] reads a two-port as a transformer with the primary
//! on port 1 and the secondary on port 2, each described with the current
//! into the port and the voltage against the common node of the
//! [`network`](crate::network) module. Coupled windings `i` with series loss
//! `R_i` and mutual inductance `M`, the linear model of Long (2000), give
//!
//! ```text
//! Z11 = R1 + jωL1     Z22 = R2 + jωL2     Z12 = Z21 = jωM        ω = 2πf
//! ```
//!
//! `M` is signed: it is positive when the dotted terminals are both at the
//! positive ports, and reversing one winding flips it and leaves `Z11` and
//! `Z22` alone. Per sample:
//!
//! | figure | definition | unit |
//! |---|---|---|
//! | `L_1`, `L_2` | `Im Z11 / ω`, `Im Z22 / ω` | H |
//! | `R_1`, `R_2` | `Re Z11`, `Re Z22` | Ω |
//! | `M` | `Im Z21 / ω`, signed | H |
//! | `k` | `M / sqrt(|L_1·L_2|)`, signed | — |
//! | `Q_1`, `Q_2` | `Im Z11 / Re Z11`, `Im Z22 / Re Z22` | — |
//! | `n` | `M / L_1 = Im Z21 / Im Z11` | — |
//! | `G_max` | maximum available gain of the sample | power ratio |
//!
//! `L_i` is the apparent series inductance, negative where winding `i` is
//! capacitive, and `R_i` its series loss. `M` is read from `Z21`; the
//! reciprocity check of [`checks`](crate::checks) says whether `Z12` agrees.
//!
//! **Turns ratio.** `n` is the open-circuit voltage ratio of the reactive
//! parts with the primary driven: a lossless pair has `V2/V1 = Z21/Z11 = M/L_1`
//! at `I2 = 0`. It is oriented secondary over primary. A perfectly coupled
//! pair has `L_2 = n²·L_1`, and leakage scales the ratio to `k·sqrt(|L_2/L_1|)`.
//!
//! **Power transfer.** `G_max` is the maximum available gain of the sample as
//! [`two_port_figures`](crate::checks::two_port_figures) reports it (Rollett;
//! Pozar ch. 12): the transducer power gain `P_L/P_AVS` as a linear ratio, the
//! largest over all passive source and load impedances, attained at a
//! simultaneous conjugate match of both ports. `P_AVS` is the available power
//! of the source and `P_L` the power dissipated in the load. With a source
//! `Z_s` on the primary and a load `Z_L` on the secondary,
//!
//! ```text
//! P_L / P_AVS = 4·Re(Z_s)·Re(Z_L)·|Z21|² / |(Z_s + Z11)(Z_L + Z22) − Z12·Z21|²
//! ```
//!
//! and for coupled inductors with `Q_i = ωL_i/R_i` its maximum is
//!
//! ```text
//! G_max = k²·Q_1·Q_2 / (1 + sqrt(1 + k²·Q_1·Q_2))²
//! ```
//!
//! with `Z_s = R_1·sqrt(1 + k²Q_1Q_2) − jωL_1` and
//! `Z_L = R_2·sqrt(1 + k²Q_1Q_2) − jωL_2`: each side resonates its winding
//! with a series reactance and sees `sqrt(1 + k²Q_1Q_2)` times its loss. An
//! uncoupled pair with positive losses transfers nothing, `G_max = 0`.
//! `G_max` is computed from the scattering matrix alone, so it is also reported
//! where `Z` does not exist, and is `None` unless the sample is
//! unconditionally stable (`μ > 1`). A lossless pair has `μ = 1` and none.
//!
//! Samples are reported in input order; the frequency axis need not be
//! increasing.
//!
//! # Four-port data
//!
//! A transformer measured between four single-ended terminals is reduced by
//! the caller: [`Network::to_mixed_mode`] pairs the terminals into windings
//! and [`Network::terminate`] loads the common-mode ports. Here the common
//! mode sees its reference, so every terminal sees `Z0` to ground; a
//! [`Load::Open`] leaves it floating. What remains is the differential
//! two-port of the windings, referred to `2·Z0`, which is the extractor's
//! input.
//!
//! ```
//! use std::f64::consts::PI;
//! use sparam::network::mixed_mode::PortPair;
//! use sparam::network::termination::Load;
//! use sparam::network::{z_to_y, Complex, ComplexMatrix, YParameters};
//! use sparam::passives::extract_transformer;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // A 1 nH primary and a 2 nH secondary with k = 0.7 at 1 GHz, measured
//! // between terminals 1, 2 (primary) and 3, 4 (secondary), the lower-numbered
//! // terminal of each winding dotted.
//! let omega = 2.0 * PI * 1e9;
//! let mutual = 0.7 * (1e-9_f64 * 2e-9).sqrt();
//! let windings = ComplexMatrix::from_row_slice(2, 2, &[
//!     Complex::new(0.0, omega * 1e-9),
//!     Complex::new(0.0, omega * mutual),
//!     Complex::new(0.0, omega * mutual),
//!     Complex::new(0.0, omega * 2e-9),
//! ]);
//! // A floating winding carries equal and opposite currents at its terminals.
//! let (sign, pair) = ([1.0, -1.0, 1.0, -1.0], [0, 0, 1, 1]);
//! let admittance = z_to_y(&windings)?;
//! let four_port = ComplexMatrix::from_fn(4, 4, |i, j| {
//!     Complex::from(sign[i] * sign[j]) * admittance[(pair[i], pair[j])]
//! });
//! let network = YParameters::new(vec![1e9], vec![four_port])?.to_scattering(&[50.0; 4])?;
//!
//! // The ports become the modes [d1, d2, c1, c2].
//! let mixed = network.to_mixed_mode([
//!     PortPair { positive: 0, negative: 1 },
//!     PortPair { positive: 2, negative: 3 },
//! ])?;
//! let differential = mixed.terminate(&[(2, Load::Matched), (3, Load::Matched)])?;
//!
//! let point = extract_transformer(&differential)?.points[0];
//! assert!((point.l1_h - 1e-9).abs() < 1e-20);
//! assert!((point.k - 0.7).abs() < 1e-12);
//! assert!((point.n - 0.7 * 2f64.sqrt()).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! # Undefined values
//!
//! The inductor impedance is evaluated exactly from the binary scattering
//! entries and rounded once; the transformer impedance matrix is the
//! [`s_to_z`](crate::network::s_to_z) conversion of the sample.
//!
//! An inductor sample has no impedance if the needed matrix does not exist
//! (`S = 1` for a one-port, a short-circuit mode for `Y`) or if the admittance
//! to be inverted is zero. A transformer sample has no impedance matrix if
//! `I − S` is singular, an open-circuit mode; every figure of that sample but
//! `G_max` is NaN and it is counted in
//! [`TransformerExtraction::undefined_samples`]. A sample whose impedance
//! exists but is not representable is an error.
//!
//! `L`, `L_1`, `L_2`, `M` are NaN at `f = 0`, and so are `k` and `n`. A
//! quotient with a zero denominator is `±∞`, and `0/0` is NaN: `Q` is `±∞`
//! when `Re Z = 0` and `Im Z ≠ 0`, and NaN when both are zero, and `Q_1`, `Q_2`
//! likewise for a lossless winding. `k` is `±∞` when one winding has zero
//! inductance and `M ≠ 0`.
//!
//! # References
//!
//! * J. R. Long, "Monolithic transformers and their application in a
//!   differential CMOS RF low-noise amplifier," *IEEE J. Solid-State
//!   Circuits*, vol. 35, no. 9, pp. 1369–1378, 2000: the coupled-inductor
//!   model of two windings with series loss.
//! * D. M. Pozar, *Microwave Engineering*, 4th ed. Wiley, 2012, ch. 12:
//!   maximum available gain and the simultaneous conjugate match. The gain is
//!   that of [`checks`](crate::checks), whose references apply.

mod pi;
pub use pi::*;

use std::f64::consts::PI;

use num_traits::ToPrimitive;

use crate::checks::two_port_figures;
use crate::network::{
    driving_point_impedance, rational, s_to_z, Complex, ComplexMatrix, Network, NetworkError,
};

/// How a two-port is driven; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Port 1 driven, port 2 (if any) shorted.
    #[default]
    SingleEnded,
    /// Balanced drive between the two ports.
    Differential,
}

/// The figures of one sample. Undefined values are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Input impedance in ohms, `None` if the sample has none.
    pub impedance: Option<Complex<f64>>,
    /// `Im Z / 2πf` in henries.
    pub inductance_h: f64,
    /// `Re Z` in ohms.
    pub resistance_ohm: f64,
    /// `Im Z / Re Z`.
    pub q: f64,
}

/// Result of [`extract`].
#[derive(Debug, Clone, PartialEq)]
pub struct Extraction {
    /// Number of samples in the full sweep.
    pub total_points: usize,
    /// Per-sample figures, in frequency order, up to the requested limit.
    pub points: Vec<Point>,
    /// `(Q_max, f_Qmax)`, `None` if no sample is inductive.
    pub q_max: Option<(f64, f64)>,
    /// Self-resonant frequency, `None` if there is no crossing in the sweep.
    pub srf_hz: Option<f64>,
}

/// The input impedance of one scattering matrix, `Ok(None)` if it has none.
/// Fails with [`NetworkError::PortCount`] unless the matrix is a one- or
/// two-port for [`Mode::SingleEnded`] and a two-port for
/// [`Mode::Differential`].
pub fn input_impedance(
    scattering: &ComplexMatrix,
    references: &[f64],
    mode: Mode,
) -> Result<Option<Complex<f64>>, NetworkError> {
    let ports = scattering.nrows();
    let one_port = ports == 1 && mode == Mode::SingleEnded;
    if !one_port && ports != 2 {
        return Err(NetworkError::PortCount {
            expected: 2,
            actual: ports,
        });
    }
    driving_point_impedance(scattering, references, mode == Mode::Differential)
}

fn point(frequency_hz: f64, impedance: Option<Complex<f64>>) -> Point {
    let z = impedance.unwrap_or(Complex::new(f64::NAN, f64::NAN));
    Point {
        frequency_hz,
        impedance,
        inductance_h: if frequency_hz > 0.0 {
            z.im / (2.0 * PI * frequency_hz)
        } else {
            f64::NAN
        },
        resistance_ohm: z.re,
        // The sign of a zero real part carries no information.
        q: z.im / if z.re == 0.0 { 0.0 } else { z.re },
    }
}

/// The last inductive sample and the first zero after it.
#[derive(Default)]
struct ResonanceBracket {
    inductive: Option<(f64, f64)>,
    zero: Option<f64>,
}

impl ResonanceBracket {
    fn crossing(&mut self, p: &Point) -> Option<f64> {
        let Some(z) = p.impedance else {
            *self = Self::default();
            return None;
        };
        if z.im > 0.0 {
            self.inductive = Some((p.frequency_hz, z.im));
            self.zero = None;
        } else if let Some((f0, x0)) = self.inductive {
            if z.im < 0.0 {
                return self.zero.or_else(|| {
                    // Form the single interpolation in exact arithmetic. Even
                    // two finite reactances of opposite sign can overflow x0−x1.
                    let x0 = rational(x0);
                    let f0 = rational(f0);
                    let offset = (rational(p.frequency_hz) - &f0) * &x0 / (&x0 - rational(z.im));
                    (f0 + offset).to_f64()
                });
            }
            self.zero.get_or_insert(p.frequency_hz);
        }
        None
    }
}

/// Extracts the figures of every sample, `Q_max` and the self-resonant
/// frequency. Returns [`NetworkError::FrequencyOrder`] at the first
/// non-increasing frequency, or an error from [`input_impedance`].
pub fn extract(network: &Network, mode: Mode) -> Result<Extraction, NetworkError> {
    extract_with_limit(network, mode, network.sample_count())
}

/// As [`extract`], retaining only the first `max_points` samples. The peak Q
/// and first resonance always use the full sweep, even for a limit of zero.
pub fn extract_with_limit(
    network: &Network,
    mode: Mode,
    max_points: usize,
) -> Result<Extraction, NetworkError> {
    if let Some(i) = network.frequencies().windows(2).position(|f| f[1] <= f[0]) {
        return Err(NetworkError::FrequencyOrder { sample: i + 1 });
    }
    let references = network.reference_impedances();
    let mut points = Vec::with_capacity(max_points.min(network.sample_count()));
    let mut q_max: Option<(f64, f64)> = None;
    let mut bracket = ResonanceBracket::default();
    let mut srf_hz = None;
    for (&hertz, s) in network.frequencies().iter().zip(network.matrices()) {
        let p = point(hertz, input_impedance(s, references, mode)?);
        let inductive = p.impedance.is_some_and(|z| z.im > 0.0 && z.re >= 0.0);
        if inductive && q_max.is_none_or(|(q, _)| p.q > q) {
            q_max = Some((p.q, p.frequency_hz));
        }
        srf_hz = srf_hz.or_else(|| bracket.crossing(&p));
        if points.len() < max_points {
            points.push(p);
        }
    }
    Ok(Extraction {
        total_points: network.sample_count(),
        points,
        q_max,
        srf_hz,
    })
}

/// The impedance matrix of one two-port sample in ohms, `V = Z·I` with the
/// current into each port; see [`extract_transformer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPortImpedance {
    /// `Z11` in ohms.
    pub z11: Complex<f64>,
    /// `Z12` in ohms.
    pub z12: Complex<f64>,
    /// `Z21` in ohms.
    pub z21: Complex<f64>,
    /// `Z22` in ohms.
    pub z22: Complex<f64>,
}

/// The transformer figures of one sample; see the module documentation.
/// Undefined values are NaN, and [`Self::g_max`] is `None` when undefined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformerPoint {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Impedance matrix in ohms, `None` if the sample has none.
    pub impedance: Option<TwoPortImpedance>,
    /// `Im Z11 / 2πf` in henries.
    pub l1_h: f64,
    /// `Im Z22 / 2πf` in henries.
    pub l2_h: f64,
    /// `Re Z11` in ohms.
    pub r1_ohm: f64,
    /// `Re Z22` in ohms.
    pub r2_ohm: f64,
    /// `Im Z21 / 2πf` in henries, signed.
    pub m_h: f64,
    /// `M / sqrt(|L_1·L_2|)`, signed.
    pub k: f64,
    /// `M / L_1`.
    pub n: f64,
    /// `Im Z11 / Re Z11`.
    pub q1: f64,
    /// `Im Z22 / Re Z22`.
    pub q2: f64,
    /// Maximum available gain as a linear power ratio, `None` unless the
    /// sample is unconditionally stable.
    pub g_max: Option<f64>,
}

/// Result of [`extract_transformer`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerExtraction {
    /// Number of samples in the full sweep.
    pub total_points: usize,
    /// Per-sample figures, in input order, up to the requested limit.
    pub points: Vec<TransformerPoint>,
    /// Samples without an impedance matrix.
    pub undefined_samples: usize,
    /// Samples that are not unconditionally stable, where `g_max` is `None`.
    pub undefined_g_max_samples: usize,
}

fn transformer_point(
    frequency_hz: f64,
    impedance: Option<TwoPortImpedance>,
    g_max: Option<f64>,
) -> TransformerPoint {
    let nan = Complex::new(f64::NAN, f64::NAN);
    let z = impedance.unwrap_or(TwoPortImpedance {
        z11: nan,
        z12: nan,
        z21: nan,
        z22: nan,
    });
    let omega = 2.0 * PI * frequency_hz;
    let (l1, l2, m) = if frequency_hz > 0.0 {
        (z.z11.im / omega, z.z22.im / omega, z.z21.im / omega)
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };
    // The sign of a zero real part carries no information.
    let q = |reactance: f64, resistance: f64| {
        reactance / if resistance == 0.0 { 0.0 } else { resistance }
    };
    TransformerPoint {
        frequency_hz,
        impedance,
        l1_h: l1,
        l2_h: l2,
        r1_ohm: z.z11.re,
        r2_ohm: z.z22.re,
        m_h: m,
        // Square roots first: |L_1·L_2| can overflow or underflow where k is finite.
        k: m / (l1.abs().sqrt() * l2.abs().sqrt()),
        n: m / if l1 == 0.0 { 0.0 } else { l1 },
        q1: q(z.z11.im, z.z11.re),
        q2: q(z.z22.im, z.z22.re),
        g_max,
    }
}

/// Extracts the transformer figures of every sample of a two-port, in input
/// order; see the module documentation. Returns [`NetworkError::PortCount`]
/// for any other port count.
pub fn extract_transformer(network: &Network) -> Result<TransformerExtraction, NetworkError> {
    extract_transformer_with_limit(network, network.sample_count())
}

/// As [`extract_transformer`], retaining only the first `max_points` samples.
/// The counts always cover the full sweep, even for a limit of zero. A sample
/// whose impedance matrix does not exist is kept with undefined figures.
pub fn extract_transformer_with_limit(
    network: &Network,
    max_points: usize,
) -> Result<TransformerExtraction, NetworkError> {
    if network.port_count() != 2 {
        return Err(NetworkError::PortCount {
            expected: 2,
            actual: network.port_count(),
        });
    }
    let references = network.reference_impedances();
    let mut points = Vec::with_capacity(max_points.min(network.sample_count()));
    let mut undefined_samples = 0;
    let mut undefined_g_max_samples = 0;
    for (&hertz, s) in network.frequencies().iter().zip(network.matrices()) {
        let impedance = match s_to_z(s, references) {
            Ok(z) => Some(TwoPortImpedance {
                z11: z[(0, 0)],
                z12: z[(0, 1)],
                z21: z[(1, 0)],
                z22: z[(1, 1)],
            }),
            // An open-circuit mode: Z does not exist at this sample.
            Err(NetworkError::Singular { .. }) => None,
            Err(error) => return Err(error),
        };
        let g_max = two_port_figures(s)?.mag;
        undefined_samples += usize::from(impedance.is_none());
        undefined_g_max_samples += usize::from(g_max.is_none());
        if points.len() < max_points {
            points.push(transformer_point(hertz, impedance, g_max));
        }
    }
    Ok(TransformerExtraction {
        total_points: network.sample_count(),
        points,
        undefined_samples,
        undefined_g_max_samples,
    })
}
