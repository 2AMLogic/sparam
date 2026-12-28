//! Physical wires between pairs of power-wave ports.

use num_rational::BigRational;

use super::termination::{connect, feedback, remaining_ports, unused_ports};
use super::{
    exact_matrix, exact_right_solve, rational, reference_step, rounded_exact, ComplexMatrix,
    ConversionStep, ExactMatrix, Network, NetworkError,
};

enum WireMatrix {
    Power(ComplexMatrix),
    Voltage {
        gamma: ExactMatrix,
        scales: Vec<BigRational>,
    },
}

impl WireMatrix {
    /// Voltage continuity and opposite port currents give `a = Γ b` at a wire.
    /// Its power-wave block is `[[r, t], [t, −r]]`, with `r = (Zq − Zp)/(Zq + Zp)`
    /// and `t = 2√(Zp Zq)/(Zq + Zp)` from the module's wave definitions.
    fn new(references: &[f64], joined: &[usize]) -> Self {
        let n = joined.len();
        let mut gamma = ComplexMatrix::zeros(n, n);
        for i in (0..n).step_by(2) {
            let (p, q) = (joined[i], joined[i + 1]);
            let (r, (unit, exponent)) = reference_step(references[p], references[q]);
            let t = libm::scalbn(unit, exponent);
            // Near total reflection, the small difference from an open or a
            // short enters the feedback denominator. Check it using r²+t²=1.
            let gap = t * t / (1.0 + r.abs());
            if r.abs() == 1.0 || ((1.0 - r.abs()) - gap).abs() > 16.0 * f64::EPSILON * gap {
                return Self::voltage_waves(references, joined);
            }
            gamma[(i, i)].re = r;
            gamma[(i + 1, i + 1)].re = -r;
            gamma[(i, i + 1)].re = t;
            gamma[(i + 1, i)].re = t;
        }
        Self::Power(gamma)
    }

    /// Voltage waves (power waves times √Z0) have rational wire coefficients.
    /// Form 1 ± r before rounding, even when r rounds to ±1 in power waves.
    fn voltage_waves(references: &[f64], joined: &[usize]) -> Self {
        let n = joined.len();
        let mut gamma = ExactMatrix::zeros(n, n);
        for i in (0..n).step_by(2) {
            let p = rational(references[joined[i]]);
            let q = rational(references[joined[i + 1]]);
            let r = (&q - &p) / (&p + &q);
            gamma[(i, i)].re = r.clone();
            gamma[(i + 1, i + 1)].re = -&r;
            gamma[(i, i + 1)].re = rational(1.0) - &r;
            gamma[(i + 1, i)].re = rational(1.0) + &r;
        }
        let scales = joined
            .iter()
            .map(|&p| rational(references[p].sqrt()))
            .collect();
        Self::Voltage { gamma, scales }
    }

    fn reduce(
        &self,
        s: &ComplexMatrix,
        kept: &[usize],
        joined: &[usize],
    ) -> Result<ComplexMatrix, NetworkError> {
        let step = ConversionStep::Connection;
        match self {
            Self::Power(gamma) => connect(s, kept, joined, gamma, step),
            Self::Voltage { gamma, scales } => {
                // Change units only on internal waves. Kept ports still use power waves.
                let mut voltage = exact_matrix(s);
                for (&p, scale) in joined.iter().zip(scales) {
                    voltage.row_mut(p).apply(|v| *v *= scale.clone());
                    voltage.column_mut(p).apply(|v| *v /= scale.clone());
                }
                let result = feedback(&voltage, kept, joined, gamma, Ok, |n, d| {
                    exact_right_solve(n, d, step)
                })?;
                rounded_exact(&result, step)
            }
        }
    }
}

impl Network {
    /// Joins each zero-based `(self_port, other_port)` pair with an ideal wire.
    /// Both networks must have exactly the same sample frequencies. Each wire
    /// enforces equal voltages and opposite currents even at unequal references.
    ///
    /// The result keeps the unjoined ports of `self`, then those of `other`,
    /// each in original order with its reference impedance. An empty list
    /// gives the block-diagonal scattering matrix of the two separate networks.
    ///
    /// [`NetworkError::PortIndex`] and [`NetworkError::DuplicatePort`] report
    /// the offending network's local index. These errors carry no side tag.
    /// Joining every port returns [`NetworkError::NoPorts`]. Feedback is solved
    /// simultaneously over ports on a path between surviving ports. A singular
    /// solve returns [`NetworkError::Singular`] with the failing sample index.
    pub fn connect(
        &self,
        other: &Network,
        pairs: &[(usize, usize)],
    ) -> Result<Network, NetworkError> {
        self.check_frequency_axis(other)?;
        let n = self.port_count();
        let m = other.port_count();
        let mut kept = unused_ports(n, pairs.iter().map(|&(p, _)| p))?;
        let other_kept = unused_ports(m, pairs.iter().map(|&(_, q)| q))?;
        kept.extend(other_kept.into_iter().map(|q| n + q));
        if kept.is_empty() {
            return Err(NetworkError::NoPorts);
        }

        let refs = [&self.references[..], &other.references[..]].concat();
        let joined: Vec<_> = pairs.iter().flat_map(|&(p, q)| [p, n + q]).collect();
        let wires = WireMatrix::new(&refs, &joined);
        let samples = self.samples.convert(|a, sample| {
            let mut both = ComplexMatrix::zeros(n + m, n + m);
            both.view_mut((0, 0), (n, n)).copy_from(a);
            both.view_mut((n, n), (m, m))
                .copy_from(&other.matrices()[sample]);
            if pairs.is_empty() {
                return Ok(both);
            }
            wires
                .reduce(&both, &kept, &joined)
                .map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: kept.iter().map(|&p| refs[p]).collect(),
        })
    }

    /// Joins two distinct zero-based ports of this network with an ideal wire.
    /// The remaining ports retain their original order and reference impedances.
    /// Unequal references and singular loops are handled as in [`Self::connect`].
    /// Returns [`NetworkError::NoPorts`] if the wire would consume the last ports.
    pub fn inner_connect(&self, p: usize, q: usize) -> Result<Network, NetworkError> {
        let kept = remaining_ports(self.port_count(), [p, q].into_iter())?;
        let joined = [p, q];
        let wires = WireMatrix::new(&self.references, &joined);
        let samples = self.samples.convert(|s, sample| {
            wires
                .reduce(s, &kept, &joined)
                .map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: kept.iter().map(|&p| self.references[p]).collect(),
        })
    }
}
