//! SPICE subcircuit emission for passive admittance and scattering models.
//!
//! [`emit_subcircuit`] turns a model into one `.SUBCKT` whose port admittance
//! is the model's `Y(s) = D + s·E + Σ_m R_m/(s − p_m)`. For a
//! [`RationalScattering`], [`emit_scattering_subcircuit`] realizes the
//! power-wave relation `b = S(s)·a` with `S(s) = D + Σ_m R_m/(s − p_m)`.
//!
//! # Supported models
//!
//! A scattering model requires a [`Verdict::Passive`] from
//! [`verify_scattering_passivity`]. An admittance model has two requirements:
//!
//! 1. [`verify_passivity`] returns [`Verdict::Passive`] for it. The check is
//!    run here, on the model being emitted. Every other verdict, and a
//!    verifier error, is rejected. A passive model is therefore also stable,
//!    with `E` positive semidefinite, and within the limits of the verifier.
//! 2. `E` is realizable with non-negative capacitors: no off-diagonal entry
//!    is positive and no row sum is negative (the sign pattern of a Maxwell
//!    capacitance matrix). A passive model outside this set, for example one
//!    with `E = [[2, 1], [1, 2]]` pF, is refused with
//!    [`SpiceError::Capacitance`]. A branch that is negative by no more than
//!    `δ = `[`RELATIVE_TOLERANCE`]`·max(‖E‖, ‖Y(jΩ)‖/Ω)` is taken as rounding
//!    noise of a fit and left out, with `Ω` `2π` times the supplied maximum
//!    frequency. Leaving it out changes an entry of `Y(jω)` by at most `ω·δ`
//!    per such branch.
//!
//! There is no further restriction on the port count, the poles (real or
//! conjugate pairs), or the signs of `D` and the residues.
//!
//! # Pins
//!
//! ```text
//! .SUBCKT <name> p1 p2 … pN ref
//! ```
//!
//! `pK` is port `K` of the model, row and column `K − 1` of its matrices, and
//! `ref` is the reference shared by all ports. The port current `I_K` flows
//! into `pK` and the port voltage is `V(pK) − V(ref)`.
//!
//! # Primitives
//!
//! Only `R`, `C` and linear `G` (voltage-controlled current source) elements
//! are written: no `L`, no Laplace or behavioural expression, no parameter
//! and no simulator-specific card. Values are in ohm, farad and siemens, in
//! the shortest decimal form that reads back as the same `f64`. Identical
//! inputs give byte-identical text.
//!
//! # Admittance realization
//!
//! * `D_ik` is a `G` element from `pi` controlled by `pk`.
//! * `E` is a capacitor `E_ii + Σ_{k≠i} E_ik` from `pi` to `ref` and a
//!   capacitor `−E_ik` between `pi` and `pk`.
//! * Each pole and each port `k` that its residue acts on get a state node,
//!   two for a conjugate pair. A state node holds the voltage of one state of
//!   a real state-space realization, scaled by `ρ = |p|`: with `R₀ = 1 kΩ` it
//!   has a capacitor `1/(ρ·R₀)`, a resistor `R₀·ρ/|Re p|` and `G` elements
//!   that inject the port voltage and, for a pair, couple the two states. A
//!   residue entry is a `G` element from `pi` controlled by the state node.
//!
//! The terminal behaviour is checked for passivity using the admittance
//! realized by the emitted component values. The circuit uses controlled
//! sources with signed transconductances. Its admittance follows from the
//! circuit equations in exact arithmetic, which simulators solve numerically.
//!
//! # Scattering realization
//!
//! Each port has two internal node voltages, `a` for the incident wave and
//! `q = a − b` for the difference between incident and reflected waves.
//! The same direct and pole terms take inputs `a` and draw currents
//! `b = S(s)·a` from nodes `q`. At each port a 1 Ω resistor joins `a` to
//! `q` and another joins `a` to `ref`. A source injects `V/√Z₀` into `a`,
//! and a source draws `q/√Z₀` from the pin, using that port's reference `Z₀`.
//! Kirchhoff's current law at `q` gives `q − a + b = 0`, and at `a` gives
//! `2a − q = V/√Z₀`. Thus `V = √Z₀·(a + b)` and `I = (a − b)/√Z₀`, the
//! [real power waves of the network model](crate::network#wave-convention).
//! This also realizes ideal opens, shorts and throughs. Driving through the
//! reference impedances and terminating the other pins gives a well-defined
//! scattering measurement even for these ideal constraints.
//!
//! Passivity applies to the terminal relation within the verifier's tolerance.
//! The realization can use negative transconductances, and individual controlled
//! sources can deliver power. A simulator solves the circuit in finite precision.

use std::fmt::{self, Write as _};

use crate::network::{Complex, ComplexMatrix};
use crate::passivity::{
    verify_passivity, verify_scattering_passivity, PassivityError, PassivityReport,
    ScatteringPassivityReport, Verdict, RELATIVE_TOLERANCE,
};
use crate::vecfit::{RationalAdmittance, RationalScattering, RealMatrix};

/// Resistance level `R₀` of the state nodes, in ohm.
const STATE_RESISTANCE: f64 = 1.0e3;
const TAU: f64 = 2.0 * std::f64::consts::PI;

/// Why no subcircuit was emitted.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SpiceError {
    /// The subcircuit name is not an ASCII letter followed by ASCII letters,
    /// digits and underscores.
    Name(String),
    /// The passivity verifier could not be run.
    Verification(PassivityError),
    /// The verifier did not return [`Verdict::Passive`].
    NotPassive(Verdict),
    /// `E` needs a negative capacitor; see the module documentation.
    Capacitance {
        /// 0-based port of the offending branch.
        row: usize,
        /// 0-based other port of the branch; equal to `row` for the branch to
        /// the reference.
        column: usize,
        /// The capacitance the branch would need, in farad.
        value: f64,
    },
    /// An element value or realized model coefficient is outside the `f64` range.
    ElementValue,
}

impl fmt::Display for SpiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => write!(f, "{name:?} is not a valid subcircuit name"),
            Self::Verification(error) => write!(f, "passivity could not be verified: {error}"),
            Self::NotPassive(verdict) => write!(
                f,
                "only a verified passive model is emitted, the verdict is {verdict:?}"
            ),
            Self::Capacitance { row, column, value } => write!(
                f,
                "unsupported realization: the capacitance branch ({row}, {column}) of E would be {value:e} F"
            ),
            Self::ElementValue => write!(f, "an element value or realized coefficient is outside the f64 range"),
        }
    }
}

impl std::error::Error for SpiceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Verification(error) => Some(error),
            _ => None,
        }
    }
}

/// The text of a subcircuit and the running element number.
struct Netlist {
    text: String,
    elements: usize,
}

impl Netlist {
    fn new(name: &str, pins: &[String]) -> Result<Self, SpiceError> {
        let mut characters = name.chars();
        if !(characters.next().is_some_and(|c| c.is_ascii_alphabetic())
            && characters.all(|c| c.is_ascii_alphanumeric() || c == '_'))
        {
            return Err(SpiceError::Name(name.to_string()));
        }
        Ok(Self {
            text: format!(".SUBCKT {name} {} ref\n", pins.join(" ")),
            elements: 0,
        })
    }

    fn finish(mut self, name: &str) -> String {
        let _ = writeln!(self.text, ".ENDS {name}");
        self.text
    }

    /// Appends one element. `value` must be finite and non-zero.
    fn element(&mut self, kind: char, nodes: &[&str], value: f64) -> Result<(), SpiceError> {
        if !value.is_normal() {
            return Err(SpiceError::ElementValue);
        }
        self.elements += 1;
        let nodes = nodes.join(" ");
        // Writing to a String cannot fail.
        let _ = writeln!(self.text, "{kind}{} {nodes} {value:e}", self.elements);
        Ok(())
    }

    /// A `G` element drawing `gain·V(control)` out of `from` into `to`;
    /// nothing for a zero gain.
    fn source(&mut self, from: &str, to: &str, control: &str, gain: f64) -> Result<(), SpiceError> {
        if gain == 0.0 {
            return Ok(());
        }
        self.element('G', &[from, to, control, "ref"], gain)
    }
}

fn nodes(prefix: &str, ports: usize) -> Vec<String> {
    (1..=ports).map(|port| format!("{prefix}{port}")).collect()
}

fn direct_terms(
    netlist: &mut Netlist,
    direct: &RealMatrix,
    inputs: &[String],
    outputs: &[String],
) -> Result<(), SpiceError> {
    for (i, output) in outputs.iter().enumerate() {
        for (k, input) in inputs.iter().enumerate() {
            netlist.source(output, "ref", input, direct[(i, k)])?;
        }
    }
    Ok(())
}

/// Capacitors of `E`, with branches negative within the tolerance left out.
fn capacitors(
    netlist: &mut Netlist,
    proportional: &RealMatrix,
    tolerance: f64,
) -> Result<RealMatrix, SpiceError> {
    let ports = proportional.nrows();
    let mut realized = RealMatrix::zeros(ports, ports);
    for row in 0..ports {
        for column in row..ports {
            let value = if row == column {
                proportional.row(row).sum()
            } else {
                -proportional[(row, column)]
            };
            if value < -tolerance {
                return Err(SpiceError::Capacitance { row, column, value });
            }
            if value > 0.0 {
                let first = format!("p{}", row + 1);
                let second = if row == column {
                    "ref".to_string()
                } else {
                    format!("p{}", column + 1)
                };
                netlist.element('C', &[&first, &second], value)?;
                realized[(row, row)] += value;
                if row != column {
                    realized[(column, column)] += value;
                    realized[(row, column)] = -value;
                    realized[(column, row)] = -value;
                }
            }
        }
    }
    Ok(realized)
}

/// The state nodes and output sources of every pole term. Returns the poles and
/// residues recovered from the same element values.
fn pole_terms(
    netlist: &mut Netlist,
    poles: &[Complex<f64>],
    residues: &[ComplexMatrix],
    inputs: &[String],
    outputs: &[String],
) -> Result<Vec<(Complex<f64>, ComplexMatrix)>, SpiceError> {
    let mut realized = Vec::new();
    let mut index = 0;
    while index < poles.len() {
        let pole = poles[index];
        let residue = &residues[index];
        let pair = pole.im != 0.0;
        let width = if pair { 2 } else { 1 };
        if residue.iter().all(|entry| *entry == Complex::from(0.0)) {
            index += width;
            continue;
        }
        let rho = pole.norm();
        let capacitance = 1.0 / (rho * STATE_RESISTANCE);
        let resistance = STATE_RESISTANCE * (rho / -pole.re);
        let coupling = pole.im / (rho * STATE_RESISTANCE);
        let drive = 1.0 / STATE_RESISTANCE;
        let weight = width as f64;
        let residue_scale = (drive / weight) / capacitance;
        let mut realized_residue = ComplexMatrix::zeros(outputs.len(), inputs.len());
        for (k, control) in inputs.iter().enumerate() {
            if residue
                .column(k)
                .iter()
                .all(|entry| *entry == Complex::from(0.0))
            {
                continue;
            }
            let first = format!("x{}_{}", index + 1, k + 1);
            let second = format!("y{}_{}", index + 1, k + 1);
            netlist.element('C', &[&first, "ref"], capacitance)?;
            netlist.element('R', &[&first, "ref"], resistance)?;
            netlist.source("ref", &first, control, drive)?;
            if pair {
                netlist.element('C', &[&second, "ref"], capacitance)?;
                netlist.element('R', &[&second, "ref"], resistance)?;
                netlist.source("ref", &first, &second, coupling)?;
                netlist.source("ref", &second, &first, -coupling)?;
            }
            for (i, output) in outputs.iter().enumerate() {
                let entry = residue[(i, k)];
                // A pair's real state-space output gains have a factor of two.
                let gain = entry * weight / rho;
                netlist.source(output, "ref", &first, gain.re)?;
                if pair {
                    netlist.source(output, "ref", &second, gain.im)?;
                }
                realized_residue[(i, k)] = gain * residue_scale;
            }
        }
        // The state equation has damping 1/(R·C), rotation coupling/C,
        // and input gain drive/C.
        let realized_pole = Complex::new(-resistance.recip() / capacitance, coupling / capacitance);
        if pair {
            if realized_pole.im == 0.0 {
                return Err(SpiceError::ElementValue);
            }
            realized.push((
                realized_pole.conj(),
                realized_residue.map(|entry| entry.conj()),
            ));
        }
        realized.push((realized_pole, realized_residue));
        // The canonical order puts the conjugate right after its partner.
        index += width;
    }
    Ok(realized)
}

/// The largest negative capacitance that counts as rounding noise: one whose
/// susceptance at the top of the band is negligible next to the admittance
/// there, or that is negligible next to `E` itself.
///
/// The verifier's tolerance on `E` is not used: it scales with the admittance
/// near the slowest pole, which can be far larger than the admittance in band.
fn capacitance_tolerance(model: &RationalAdmittance, max_sample_frequency_hz: f64) -> f64 {
    let in_band = model.evaluate(max_sample_frequency_hz).norm() / (TAU * max_sample_frequency_hz);
    let scale = model.proportional().norm();
    // An overflowing evaluation must not widen the allowance without bound.
    RELATIVE_TOLERANCE
        * if in_band.is_finite() {
            scale.max(in_band)
        } else {
            scale
        }
}

/// Verifies `model` and emits it as the subcircuit `name`.
///
/// `max_sample_frequency_hz` is the largest frequency of the data the model
/// describes, as for [`verify_passivity`]. The result ends with `.ENDS` and a
/// newline. See the module documentation for the supported models, the pins
/// and the realization.
///
/// # Errors
///
/// See [`SpiceError`].
///
/// # Examples
///
/// ```
/// use sparam::spice::emit_subcircuit;
/// use sparam::vecfit::{RationalAdmittance, RealMatrix};
///
/// let model = RationalAdmittance::new(
///     Vec::new(),
///     Vec::new(),
///     RealMatrix::from_element(1, 1, 2.0e-3),
///     RealMatrix::from_element(1, 1, 1.0e-12),
/// )
/// .unwrap();
/// let text = emit_subcircuit(&model, "shunt", 1.0e9).unwrap();
/// assert_eq!(
///     text,
///     ".SUBCKT shunt p1 ref\nG1 p1 ref p1 ref 2e-3\nC2 p1 ref 1e-12\n.ENDS shunt\n"
/// );
/// ```
pub fn emit_subcircuit(
    model: &RationalAdmittance,
    name: &str,
    max_sample_frequency_hz: f64,
) -> Result<String, SpiceError> {
    Ok(realize_subcircuit(model, name, max_sample_frequency_hz)?.text)
}

/// A verified subcircuit and the terminal model realized by its component values.
pub struct RealizedSubcircuit<Model = RationalAdmittance, Report = PassivityReport> {
    /// SPICE text with the pin order described in the module documentation.
    pub text: String,
    /// The terminal response, including any change from component rounding
    /// or omitted branches.
    pub model: Model,
    /// Passivity verification of the realized model.
    pub passivity: Report,
}

fn verify(model: &RationalAdmittance, max_frequency: f64) -> Result<PassivityReport, SpiceError> {
    let report = verify_passivity(model, max_frequency).map_err(SpiceError::Verification)?;
    if report.verdict != Verdict::Passive {
        return Err(SpiceError::NotPassive(report.verdict));
    }
    Ok(report)
}

/// Performs [`emit_subcircuit`] and returns the realized admittance for
/// comparisons against network samples at their original port references.
///
/// # Errors
/// See [`SpiceError`].
pub fn realize_subcircuit(
    model: &RationalAdmittance,
    name: &str,
    max_sample_frequency_hz: f64,
) -> Result<RealizedSubcircuit, SpiceError> {
    let pins = nodes("p", model.ports());
    let mut netlist = Netlist::new(name, &pins)?;
    let mut passivity = verify(model, max_sample_frequency_hz)?;

    direct_terms(&mut netlist, model.direct(), &pins, &pins)?;
    let proportional = capacitors(
        &mut netlist,
        model.proportional(),
        capacitance_tolerance(model, max_sample_frequency_hz),
    )?;
    let terms = pole_terms(&mut netlist, model.poles(), model.residues(), &pins, &pins)?;
    let (poles, residues) = terms.into_iter().unzip();
    let realized = RationalAdmittance::new(poles, residues, model.direct().clone(), proportional)
        .map_err(|_| SpiceError::ElementValue)?;
    if realized != *model {
        passivity = verify(&realized, max_sample_frequency_hz)?;
    }
    Ok(RealizedSubcircuit {
        text: netlist.finish(name),
        model: realized,
        passivity,
    })
}

/// Verifies a scattering model from DC to infinity and emits it as
/// `.SUBCKT <name> p1 … pN ref`. Each pin uses its model reference impedance.
///
/// # Errors
///
/// Returns [`SpiceError::NotPassive`] with the verifier's verdict, or a
/// [`SpiceError`] for an invalid name or an unrepresentable element value.
pub fn emit_scattering_subcircuit(
    model: &RationalScattering,
    name: &str,
) -> Result<String, SpiceError> {
    Ok(realize_scattering_subcircuit(model, name)?.text)
}

/// Emits the power-wave subcircuit and returns its verified scattering model
/// for comparison with samples at the original port references.
///
/// # Errors
/// See [`emit_scattering_subcircuit`].
pub fn realize_scattering_subcircuit(
    model: &RationalScattering,
    name: &str,
) -> Result<RealizedSubcircuit<RationalScattering, ScatteringPassivityReport>, SpiceError> {
    let ports = model.ports();
    let pins = nodes("p", ports);
    let mut netlist = Netlist::new(name, &pins)?;
    let verify = |model: &RationalScattering| {
        let report = verify_scattering_passivity(model);
        if report.verdict == Verdict::Passive {
            Ok(report)
        } else {
            Err(SpiceError::NotPassive(report.verdict))
        }
    };
    let mut passivity = verify(model)?;

    let incident = nodes("a", ports);
    let difference = nodes("q", ports);
    for (k, &reference) in model.reference_impedances().iter().enumerate() {
        let (pin, a, q) = (&pins[k], &incident[k], &difference[k]);
        let gain = 1.0 / reference.sqrt();
        netlist.element('R', &[a, "ref"], 1.0)?;
        netlist.element('R', &[a, q], 1.0)?;
        netlist.source("ref", a, pin, gain)?;
        netlist.source(pin, "ref", q, gain)?;
    }
    direct_terms(&mut netlist, model.direct(), &incident, &difference)?;
    let terms = pole_terms(
        &mut netlist,
        model.poles(),
        model.residues(),
        &incident,
        &difference,
    )?;
    let (poles, residues) = terms.into_iter().unzip();
    let realized = RationalScattering::new(
        poles,
        residues,
        model.direct().clone(),
        model.reference_impedances().to_vec(),
    )
    .map_err(|_| SpiceError::ElementValue)?;
    if realized != *model {
        passivity = verify(&realized)?;
    }
    Ok(RealizedSubcircuit {
        text: netlist.finish(name),
        model: realized,
        passivity,
    })
}
