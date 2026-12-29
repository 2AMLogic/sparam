//! The Π-model extraction documented in [`super`].

use std::f64::consts::PI;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::{point, ResonanceBracket};
use crate::network::{
    balanced_impedance, exact_matrix, rational, rounded_complex, rounded_surd, Complex,
    ComplexMatrix, ExactComplex, Network, NetworkError, YParameters,
};

/// A shunt whose conditioning metric is below this is ill-conditioned; see the
/// [module documentation](super).
pub const PI_CONDITIONING_THRESHOLD: f64 = 1e-12;

/// The Π model of one sample. Undefined values are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiPoint {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Series inductance in henries.
    pub l_s_h: f64,
    /// Series resistance in ohms.
    pub r_s_ohm: f64,
    /// Shunt capacitance at port 1 in farads.
    pub c_p1_f: f64,
    /// Shunt conductance at port 1 in siemens.
    pub g_p1_s: f64,
    /// Shunt capacitance at port 2 in farads.
    pub c_p2_f: f64,
    /// Shunt conductance at port 2 in siemens.
    pub g_p2_s: f64,
    /// `Q` at port 1 with port 2 shorted.
    pub q_1: f64,
    /// `Q` at port 2 with port 1 shorted.
    pub q_2: f64,
    /// `Q` of the balanced drive.
    pub q_diff: f64,
    /// `|Y12 − Y21| / max(|Y12|, |Y21|)`, NaN if both are zero.
    pub reciprocity_residual: f64,
    /// `ω |C_p| / |Y12|` of shunt 1 and `ω |C_p| / |Y21|` of shunt 2, `None`
    /// where there is no metric.
    pub conditioning: [Option<f64>; 2],
}

impl PiPoint {
    /// Whether shunt 1 and shunt 2 are ill-conditioned.
    pub fn ill_conditioned(&self) -> [bool; 2] {
        self.conditioning
            .map(|metric| metric.is_some_and(|m| m < PI_CONDITIONING_THRESHOLD))
    }
}

/// The conditioning of one shunt over the full sweep.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PiConditioning {
    /// Samples below [`PI_CONDITIONING_THRESHOLD`].
    pub ill_conditioned_samples: usize,
    /// The smallest metric and the first frequency at which it occurs.
    pub min: Option<(f64, f64)>,
}

/// Result of [`extract_pi_model`]. Everything but `points` covers the full
/// sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct PiModel {
    /// Number of samples in the full sweep.
    pub total_points: usize,
    /// Per-sample values, in frequency order, up to the requested limit.
    pub points: Vec<PiPoint>,
    /// Self-resonant frequency at port 1 with port 2 shorted.
    pub srf_port_1_hz: Option<f64>,
    /// Self-resonant frequency at port 2 with port 1 shorted.
    pub srf_port_2_hz: Option<f64>,
    /// Self-resonant frequency of the balanced drive.
    pub srf_differential_hz: Option<f64>,
    /// Conditioning of shunt 1 and shunt 2.
    pub conditioning: [PiConditioning; 2],
    /// The largest reciprocity residual and the first frequency at which it
    /// occurs.
    pub max_reciprocity_residual: Option<(f64, f64)>,
}

/// `p + q √r`, exactly. `r` is common to the entries of one matrix.
#[derive(Clone)]
struct Surd {
    p: ExactComplex,
    q: ExactComplex,
}

impl Surd {
    fn rational(p: ExactComplex) -> Self {
        Self { p, q: zero() }
    }

    fn radical(q: ExactComplex) -> Self {
        Self { p: zero(), q }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            p: &self.p + &other.p,
            q: &self.q + &other.q,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            p: &self.p - &other.p,
            q: &self.q - &other.q,
        }
    }
}

fn zero() -> ExactComplex {
    Complex::new(BigRational::zero(), BigRational::zero())
}

/// The exact admittance matrix: `[Y11, Y12, Y21, Y22]` is `y / denominator`.
/// Keeping the common denominator apart keeps the rationals small.
struct Admittance {
    y: [Surd; 4],
    denominator: ExactComplex,
    ratio: BigRational,
}

impl Admittance {
    fn from_admittance(matrix: &ComplexMatrix) -> Self {
        let y = exact_matrix(matrix);
        Self {
            y: [(0, 0), (0, 1), (1, 0), (1, 1)].map(|index| Surd::rational(y[index].clone())),
            denominator: Complex::new(rational(1.0), BigRational::zero()),
            ratio: rational(1.0),
        }
    }

    /// `None` if `I + S` is singular.
    fn from_scattering(matrix: &ComplexMatrix, references: &[f64]) -> Option<Self> {
        let s = exact_matrix(matrix);
        let one = Complex::new(rational(1.0), BigRational::zero());
        let (s11, s12, s21, s22) = (&s[(0, 0)], &s[(0, 1)], &s[(1, 0)], &s[(1, 1)]);
        let coupling = s12 * s21;
        let determinant = (&one + s11) * (&one + s22) - &coupling;
        if determinant.is_zero() {
            return None;
        }
        let z1 = rational(references[0]);
        let ratio = &z1 / rational(references[1]);
        let n11 = (&one - s11) * (&one + s22) + &coupling;
        let n22 = (&one + s11) * (&one - s22) + &coupling;
        let transfer = |s: &ExactComplex| Surd::radical(-(s + s));
        Some(Self {
            y: [
                Surd::rational(n11),
                transfer(s12),
                transfer(s21),
                Surd::rational(n22 * &ratio),
            ],
            denominator: determinant * z1,
            ratio,
        })
    }

    /// The exact entry with numerator `n`.
    fn entry(&self, n: &Surd) -> Surd {
        Surd {
            p: &n.p / &self.denominator,
            q: &n.q / &self.denominator,
        }
    }

    /// `−1 / Y12`, exactly. `None` if `Y12 = 0`.
    fn series_impedance(&self) -> Option<Surd> {
        let y12 = &self.y[1];
        let minus = -self.denominator.clone();
        // A transfer numerator is rational (from Y) or a multiple of √r
        // (from S), never a sum, and `1/√r = √r/r`.
        if !y12.q.is_zero() {
            let r = Complex::new(self.ratio.clone(), BigRational::zero());
            Some(Surd::radical(minus / (&y12.q * r)))
        } else if !y12.p.is_zero() {
            Some(Surd::rational(minus / &y12.p))
        } else {
            None
        }
    }

    /// `(a + b √r) / divisor` rounded once, `None` if it is not finite.
    fn real(&self, a: &BigRational, b: &BigRational, divisor: &BigRational) -> Option<f64> {
        let real = |x: &BigRational| Complex::new(x / divisor, BigRational::zero());
        rounded_surd(&real(a), &real(b), &self.ratio).map(|z| z.re)
    }

    /// The real part of `value`, and its imaginary part divided by `omega`,
    /// each rounded once on its own. NaN where undefined.
    fn branch(&self, value: Option<&Surd>, omega: &BigRational) -> (f64, f64) {
        let Some(v) = value else {
            return (f64::NAN, f64::NAN);
        };
        let direct = self.real(&v.p.re, &v.q.re, &rational(1.0));
        let reactive = (!omega.is_zero())
            .then(|| self.real(&v.p.im, &v.q.im, omega))
            .flatten();
        (direct.unwrap_or(f64::NAN), reactive.unwrap_or(f64::NAN))
    }

    /// `|Im shunt| / |Y_t|` for the transfer entry with numerator `transfer`,
    /// `None` if that is zero. Both are scaled exactly before rounding, so
    /// neither can underflow on its own.
    fn conditioning(&self, shunt: &Surd, transfer: &Surd) -> Option<f64> {
        let y = self.entry(transfer);
        let scale = largest_component(&[coefficient(&y)])?;
        let factor = Complex::new(scale.clone(), BigRational::zero());
        let norm = rounded_surd(&(&y.p / &factor), &(&y.q / &factor), &self.ratio)?.norm();
        // The susceptance overflows only if the metric is beyond `f64`.
        let susceptance = self
            .real(&shunt.p.im, &shunt.q.im, &scale)
            .map_or(f64::INFINITY, f64::abs);
        Some(susceptance / norm)
    }

    /// `|Y12 − Y21| / max(|Y12|, |Y21|)`, NaN if both are zero. The common
    /// denominator and `√r` cancel.
    fn reciprocity_residual(&self) -> f64 {
        let (a, b) = (coefficient(&self.y[1]), coefficient(&self.y[2]));
        let Some(scale) = largest_component(&[a, b]) else {
            return f64::NAN;
        };
        let factor = Complex::new(scale, BigRational::zero());
        let norm = |value: &ExactComplex| rounded_complex(&(value / &factor)).norm();
        norm(&(a - b)) / norm(a).max(norm(b))
    }

    /// `scale` divided by the entry with numerator `n`, rounded once.
    fn reciprocal(&self, scale: f64, n: &Surd) -> Option<Complex<f64>> {
        let scale = Complex::new(rational(scale), BigRational::zero());
        balanced_impedance(
            &self.denominator * scale,
            n.p.clone(),
            n.q.clone(),
            self.ratio.clone(),
        )
    }
}

/// The nonzero part of a transfer numerator: rational or a multiple of `√r`.
fn coefficient(n: &Surd) -> &ExactComplex {
    if n.q.is_zero() {
        &n.p
    } else {
        &n.q
    }
}

/// The largest real or imaginary magnitude, `None` if all are zero.
fn largest_component(values: &[&ExactComplex]) -> Option<BigRational> {
    values
        .iter()
        .flat_map(|v| [v.re.abs(), v.im.abs()])
        .max()
        .filter(|max| !max.is_zero())
}

/// The sample's figures, and the three driving-point sample points for the
/// resonance search.
fn sample(frequency_hz: f64, admittance: Option<&Admittance>) -> (PiPoint, [super::Point; 3]) {
    // Exact, so that only each reported value is ever narrowed.
    let omega = rational(2.0 * PI) * rational(frequency_hz);
    let mut series = (f64::NAN, f64::NAN);
    let mut shunts = [(f64::NAN, f64::NAN); 2];
    let mut residual = f64::NAN;
    let mut conditioning = [None; 2];
    let mut impedances = [None; 3];
    if let Some(a) = admittance {
        let [y11, y12, y21, y22] = &a.y;
        series = a.branch(a.series_impedance().as_ref(), &omega);
        let sums = [y11.add(y12), y22.add(y21)].map(|sum| a.entry(&sum));
        shunts = [0, 1].map(|i| a.branch(Some(&sums[i]), &omega));
        if frequency_hz > 0.0 {
            conditioning = [(0, y12), (1, y21)].map(|(i, y)| a.conditioning(&sums[i], y));
        }
        residual = a.reciprocity_residual();
        impedances = [
            a.reciprocal(1.0, y11),
            a.reciprocal(1.0, y22),
            a.reciprocal(4.0, &y11.add(y22).sub(y12).sub(y21)),
        ];
    }
    let ports = impedances.map(|z| point(frequency_hz, z));
    let figures = PiPoint {
        frequency_hz,
        l_s_h: series.1,
        r_s_ohm: series.0,
        c_p1_f: shunts[0].1,
        g_p1_s: shunts[0].0,
        c_p2_f: shunts[1].1,
        g_p2_s: shunts[1].0,
        q_1: ports[0].q,
        q_2: ports[1].q,
        q_diff: ports[2].q,
        reciprocity_residual: residual,
        conditioning,
    };
    (figures, ports)
}

fn model(
    frequencies: &[f64],
    admittances: impl Iterator<Item = Option<Admittance>>,
    max_points: usize,
) -> Result<PiModel, NetworkError> {
    if let Some(i) = frequencies.windows(2).position(|f| f[1] <= f[0]) {
        return Err(NetworkError::FrequencyOrder { sample: i + 1 });
    }
    let mut points = Vec::with_capacity(max_points.min(frequencies.len()));
    let mut brackets: [ResonanceBracket; 3] = Default::default();
    let mut srf = [None; 3];
    let mut conditioning = [PiConditioning::default(); 2];
    let mut max_residual: Option<(f64, f64)> = None;
    for (&hertz, admittance) in frequencies.iter().zip(admittances) {
        let (figures, ports) = sample(hertz, admittance.as_ref());
        for ((srf, bracket), port) in srf.iter_mut().zip(&mut brackets).zip(&ports) {
            *srf = srf.or_else(|| bracket.crossing(port));
        }
        for ((summary, metric), flagged) in conditioning
            .iter_mut()
            .zip(figures.conditioning)
            .zip(figures.ill_conditioned())
        {
            summary.ill_conditioned_samples += usize::from(flagged);
            if let Some(metric) = metric {
                if summary.min.is_none_or(|(min, _)| metric < min) {
                    summary.min = Some((metric, hertz));
                }
            }
        }
        let residual = figures.reciprocity_residual;
        if !residual.is_nan() && max_residual.is_none_or(|(max, _)| residual > max) {
            max_residual = Some((residual, hertz));
        }
        if points.len() < max_points {
            points.push(figures);
        }
    }
    Ok(PiModel {
        total_points: frequencies.len(),
        points,
        srf_port_1_hz: srf[0],
        srf_port_2_hz: srf[1],
        srf_differential_hz: srf[2],
        conditioning,
        max_reciprocity_residual: max_residual,
    })
}

/// Extracts the Π model of a two-port [`Network`], honouring its per-port
/// references. Fails with [`NetworkError::PortCount`] unless it has two ports,
/// or [`NetworkError::FrequencyOrder`] at the first non-increasing frequency.
pub fn extract_pi_model(network: &Network) -> Result<PiModel, NetworkError> {
    extract_pi_model_with_limit(network, network.sample_count())
}

/// As [`extract_pi_model`], retaining only the first `max_points` samples. The
/// summaries always use the full sweep.
pub fn extract_pi_model_with_limit(
    network: &Network,
    max_points: usize,
) -> Result<PiModel, NetworkError> {
    two_ports(network.port_count())?;
    let references = network.reference_impedances();
    model(
        network.frequencies(),
        network
            .matrices()
            .iter()
            .map(|s| Admittance::from_scattering(s, references)),
        max_points,
    )
}

/// As [`extract_pi_model`], from admittance parameters in siemens.
pub fn extract_pi_model_from_admittance(admittance: &YParameters) -> Result<PiModel, NetworkError> {
    two_ports(admittance.port_count())?;
    model(
        admittance.frequencies(),
        admittance
            .matrices()
            .iter()
            .map(|y| Some(Admittance::from_admittance(y))),
        admittance.sample_count(),
    )
}

fn two_ports(actual: usize) -> Result<(), NetworkError> {
    if actual == 2 {
        Ok(())
    } else {
        Err(NetworkError::PortCount {
            expected: 2,
            actual,
        })
    }
}
