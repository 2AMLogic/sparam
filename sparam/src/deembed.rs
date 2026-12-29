//! Lumped open and short de-embedding of RF pads and leads from a two-port.
//!
//! Every method treats the fixture parasitics as lumped elements and removes
//! them by adding or subtracting matrices, frequency by frequency. Shunt
//! parasitics (pads) add in admittance `Y` (siemens) and series parasitics
//! (leads) add in impedance `Z` (ohms). With `m` the measurement, `o` the open
//! standard and `s` the short standard:
//!
//! | Function | Fixture, from the probes to the DUT | Corrected DUT |
//! |---|---|---|
//! | [`deembed_open`] | shunt | `Y = Ym − Yo` |
//! | [`deembed_short`] | series | `Z = Zm − Zs` |
//! | [`deembed_open_short`] | shunt, then series | `Z = (Ym − Yo)⁻¹ − (Ys − Yo)⁻¹` |
//! | [`deembed_short_open`] | series, then shunt | `Y = (Zm − Zs)⁻¹ − (Zo − Zs)⁻¹` |
//!
//! The open standard is the fixture with nothing at the DUT plane. The short
//! standard is the fixture with both DUT terminals shorted to ground. Each
//! correction holds only as far as the fixture has the topology of its row:
//! distributed fixtures need [`trl`](crate::trl) instead.
//!
//! # Inputs and output
//!
//! Every input is a two-port, and the standards have exactly the frequencies of
//! the measurement; resample beforehand with
//! [`Network::resample`](crate::network::Network::resample) if needed. Each
//! input is read with its own real, positive per-port references, which need
//! not agree. The result has the frequencies and references of the
//! measurement. Intermediate matrices are never rounded through a file.
//! Noise data is not de-embedded.
//!
//! A conversion or inversion that does not exist at some sample is a
//! [`DeembedError::Conversion`]. An open-short or short-open correction needs
//! each corrected matrix to be invertible, so a DUT without a path to ground,
//! for example a lone series element, cannot pass through
//! [`deembed_open_short`]. Subtracting nearly equal matrices loses precision;
//! only a matrix that is singular to working precision is reported.
//!
//! M. C. A. M. Koolen, J. A. M. Geelen and M. P. J. G. Versleijen, "An improved
//! de-embedding technique for on-wafer high-frequency characterization," Proc.
//! IEEE BCTM, 1991, pp. 188–191. <https://doi.org/10.1109/BIPOL.1991.160985>.
//! Short-open is the same construction with the two topologies exchanged.
//!
//! ```
//! use sparam::deembed::{deembed_open_short, DeembedError};
//! use sparam::network::Network;
//!
//! # fn correct(dut: &Network, open: &Network, short: &Network) -> Result<Network, DeembedError> {
//! deembed_open_short(dut, open, short)
//! # }
//! ```

use std::fmt;

use crate::network::{
    s_to_y, s_to_z, y_to_s, y_to_z, z_to_s, z_to_y, ComplexMatrix, Network, NetworkError,
};

/// A network supplied to a de-embedding function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// The measurement of the DUT inside the fixture.
    Measurement,
    /// The open standard.
    Open,
    /// The short standard.
    Short,
}

impl Input {
    fn name(self) -> &'static str {
        match self {
            Self::Measurement => "measurement",
            Self::Open => "open standard",
            Self::Short => "short standard",
        }
    }
}

/// The matrix that was being converted or inverted when a correction failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Operand {
    /// The S parameters of an input, converted to Y or Z.
    Input(Input),
    /// The measurement less the outer standard: `Ym − Yo` or `Zm − Zs`.
    CorrectedMeasurement,
    /// The short standard less the open: `Ys − Yo`.
    CorrectedShort,
    /// The open standard less the short: `Zo − Zs`.
    CorrectedOpen,
    /// The de-embedded DUT, converted to S parameters.
    Dut,
}

impl Operand {
    fn name(self) -> &'static str {
        match self {
            Self::Input(input) => input.name(),
            Self::CorrectedMeasurement => "corrected measurement",
            Self::CorrectedShort => "corrected short standard",
            Self::CorrectedOpen => "corrected open standard",
            Self::Dut => "de-embedded DUT",
        }
    }
}

/// Why a network could not be de-embedded.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeembedError {
    /// An input is not a two-port.
    PortCount {
        /// The offending input.
        input: Input,
        /// Its port count.
        actual: usize,
    },
    /// A standard is not sampled at the frequencies of the measurement.
    FrequencyGrid {
        /// The offending standard.
        input: Input,
        /// 0-based index of the first sample that differs, or that only one of
        /// the two networks has.
        sample: usize,
    },
    /// A conversion, subtraction or inversion failed at one sample.
    Conversion {
        /// The matrix being converted.
        operand: Operand,
        /// 0-based index of the failing sample.
        sample: usize,
        /// The failure, which names the conversion step. Its own sample index
        /// is `None`.
        source: NetworkError,
    },
    /// The result could not be assembled into a network.
    Network(NetworkError),
}

impl fmt::Display for DeembedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PortCount { input, actual } => write!(
                f,
                "de-embedding needs two-ports; the {} has {actual} port(s)",
                input.name()
            ),
            Self::FrequencyGrid { input, sample } => write!(
                f,
                "the frequencies of the {} differ from the measurement at sample {sample}",
                input.name()
            ),
            Self::Conversion {
                operand,
                sample,
                source,
            } => write!(
                f,
                "{} at frequency sample {sample}: {source}",
                operand.name()
            ),
            Self::Network(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DeembedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Conversion { source, .. } => Some(source),
            Self::Network(error) => Some(error),
            _ => None,
        }
    }
}

/// Removes shunt pad parasitics: `Y = Ym − Yo`.
///
/// See the [module documentation](self) for the fixture model and the errors.
pub fn deembed_open(measured: &Network, open: &Network) -> Result<Network, DeembedError> {
    correct(measured, &[(Input::Open, open)], |sample| {
        let y = sample.admittance(0)? - sample.admittance(1)?;
        sample.scattering(y_to_s, &y)
    })
}

/// Removes series lead parasitics: `Z = Zm − Zs`.
///
/// See the [module documentation](self) for the fixture model and the errors.
pub fn deembed_short(measured: &Network, short: &Network) -> Result<Network, DeembedError> {
    correct(measured, &[(Input::Short, short)], |sample| {
        let z = sample.impedance(0)? - sample.impedance(1)?;
        sample.scattering(z_to_s, &z)
    })
}

/// Removes shunt pads and then series leads:
/// `Z = (Ym − Yo)⁻¹ − (Ys − Yo)⁻¹`.
///
/// See the [module documentation](self) for the fixture model and the errors.
pub fn deembed_open_short(
    measured: &Network,
    open: &Network,
    short: &Network,
) -> Result<Network, DeembedError> {
    let standards = [(Input::Open, open), (Input::Short, short)];
    correct(measured, &standards, |sample| {
        let pads = sample.admittance(1)?;
        let dut = sample.admittance(0)? - &pads;
        let leads = sample.admittance(2)? - &pads;
        let dut = sample.invert(y_to_z, &dut, Operand::CorrectedMeasurement)?;
        let leads = sample.invert(y_to_z, &leads, Operand::CorrectedShort)?;
        sample.scattering(z_to_s, &(dut - leads))
    })
}

/// Removes series leads and then shunt pads:
/// `Y = (Zm − Zs)⁻¹ − (Zo − Zs)⁻¹`.
///
/// See the [module documentation](self) for the fixture model and the errors.
pub fn deembed_short_open(
    measured: &Network,
    short: &Network,
    open: &Network,
) -> Result<Network, DeembedError> {
    let standards = [(Input::Short, short), (Input::Open, open)];
    correct(measured, &standards, |sample| {
        let leads = sample.impedance(1)?;
        let dut = sample.impedance(0)? - &leads;
        let pads = sample.impedance(2)? - &leads;
        let dut = sample.invert(z_to_y, &dut, Operand::CorrectedMeasurement)?;
        let pads = sample.invert(z_to_y, &pads, Operand::CorrectedOpen)?;
        sample.scattering(y_to_s, &(dut - pads))
    })
}

type FromScattering = fn(&ComplexMatrix, &[f64]) -> Result<ComplexMatrix, NetworkError>;
type ToScattering = FromScattering;
type Inverse = fn(&ComplexMatrix) -> Result<ComplexMatrix, NetworkError>;

/// One frequency of the measurement (index 0) and its standards.
struct Sample<'a> {
    inputs: &'a [(Input, &'a Network)],
    index: usize,
}

impl Sample<'_> {
    fn fail(&self, operand: Operand, source: NetworkError) -> DeembedError {
        DeembedError::Conversion {
            operand,
            sample: self.index,
            source,
        }
    }

    fn physical(
        &self,
        which: usize,
        convert: FromScattering,
    ) -> Result<ComplexMatrix, DeembedError> {
        let (input, network) = self.inputs[which];
        convert(
            &network.matrices()[self.index],
            network.reference_impedances(),
        )
        .map_err(|source| self.fail(Operand::Input(input), source))
    }

    fn admittance(&self, which: usize) -> Result<ComplexMatrix, DeembedError> {
        self.physical(which, s_to_y)
    }

    fn impedance(&self, which: usize) -> Result<ComplexMatrix, DeembedError> {
        self.physical(which, s_to_z)
    }

    fn invert(
        &self,
        inverse: Inverse,
        matrix: &ComplexMatrix,
        operand: Operand,
    ) -> Result<ComplexMatrix, DeembedError> {
        // A difference that overflowed is rejected here as a non-finite entry.
        inverse(matrix).map_err(|source| self.fail(operand, source))
    }

    /// The DUT in the references of the measurement.
    fn scattering(
        &self,
        convert: ToScattering,
        matrix: &ComplexMatrix,
    ) -> Result<ComplexMatrix, DeembedError> {
        convert(matrix, self.inputs[0].1.reference_impedances())
            .map_err(|source| self.fail(Operand::Dut, source))
    }
}

/// Validates the inputs and applies `correction` to every frequency.
fn correct(
    measured: &Network,
    standards: &[(Input, &Network)],
    correction: impl Fn(&Sample<'_>) -> Result<ComplexMatrix, DeembedError>,
) -> Result<Network, DeembedError> {
    let mut inputs = vec![(Input::Measurement, measured)];
    inputs.extend_from_slice(standards);
    for &(input, network) in &inputs {
        if network.port_count() != 2 {
            return Err(DeembedError::PortCount {
                input,
                actual: network.port_count(),
            });
        }
    }
    let axis = measured.frequencies();
    for &(input, network) in standards {
        let other = network.frequencies();
        if other != axis {
            let shared = axis.iter().zip(other).take_while(|(a, b)| a == b).count();
            return Err(DeembedError::FrequencyGrid {
                input,
                sample: shared,
            });
        }
    }
    let scattering = (0..measured.sample_count())
        .map(|index| {
            correction(&Sample {
                inputs: &inputs,
                index,
            })
        })
        .collect::<Result<_, _>>()?;
    Network::new(
        axis.to_vec(),
        measured.reference_impedances().to_vec(),
        scattering,
    )
    .map_err(DeembedError::Network)
}
