//! `sparam fit`: Touchstone samples to a verified passive SPICE subcircuit and
//! a JSON report.
//!
//! # Steps
//!
//! The file is read with its per-port references, an admittance model is
//! fitted, passivity is enforced, the model is emitted as a subcircuit and the
//! admittance realized by the emitted deck is compared with the samples.
//! Nothing is written unless every step succeeds and the RMS S error is at
//! most [`MAX_RMS_S_ERROR`].
//!
//! # Fit order
//!
//! With `--real-poles` or `--pole-pairs` exactly that order is fitted (the
//! other count defaults to 0). Otherwise the orders 1 to [`MAX_AUTO_ORDER`]
//! are tried in turn, each first as conjugate pairs (plus one real pole if the
//! order is odd) and then, from order 2, as real poles only. The first
//! candidate with an RMS S error of at most [`TARGET_RMS_S_ERROR`] is taken;
//! if there is none, the candidate with the smallest error that succeeded.
//! The search stops where the samples are too few for the order.
//!
//! # Error metrics
//!
//! `S_sample` is a sample of the input and `S_model` the S matrix of the final
//! deck at the same frequency and the same per-port references. All metrics
//! cover all samples and matrix entries. In the report's `errors` object:
//!
//! * `rms_s`, `max_s`: RMS and maximum of `|S_model − S_sample|`,
//!   dimensionless (linear, complex).
//! * `magnitude_db.rms`, `.max`: of `|20·log10|S_model| − 20·log10|S_sample||`,
//!   in dB.
//! * `phase_deg.rms`, `.max`: of `|arg S_model − arg S_sample|`, the signed
//!   difference first wrapped into `(−180, 180]` degrees.
//!
//! dB and phase mean nothing near zero. An entry for which `|S_sample|` or
//! `|S_model|` is below [`MAGNITUDE_FLOOR`] is left out of both and counted in
//! `excluded_entries`; `compared_entries` counts the rest. With no compared
//! entry the dB and phase values are `null`. The linear errors include every
//! entry.
//!
//! # Outputs
//!
//! Each output must be absent or a regular file, and must be neither the input
//! nor the other output. Each output directory is reserved for the duration
//! of publication, so competing runs sharing a directory may get an output
//! error. Both files are staged privately with the existing permission bits
//! on Unix, then renamed into place. If the second rename fails, the first
//! is undone. A process killed during publication can leave the directory's
//! `.sparam-fit.lock` and any staged or backed-up files for recovery. See
//! `publish.rs`, which `deembed` shares.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparam::network::{y_to_s, ComplexMatrix, Network};
use sparam::passivity::{enforce_passivity, EnforcementResult, EnforcementSettings};
use sparam::spice::{realize_subcircuit, SpiceError};
use sparam::touchstone::read_file;
use sparam::vecfit::{fit_scattering, FitError, FitSettings, RationalAdmittance};

use crate::publish::{
    self, commit, lock_directories, same_file, stage, Destination, STAGED_FIRST, STAGED_SECOND,
};

const SCHEMA_VERSION: u32 = 1;
/// Largest RMS S error of an accepted model.
pub const MAX_RMS_S_ERROR: f64 = 0.01;
/// RMS S error at which the automatic order search stops.
pub const TARGET_RMS_S_ERROR: f64 = 0.001;
/// Largest order the automatic search tries.
pub const MAX_AUTO_ORDER: usize = 20;
/// Magnitude below which an entry has no dB or phase error.
pub const MAGNITUDE_FLOOR: f64 = 1e-3;
/// Most per-port references listed.
const MAX_REFERENCES: usize = 64;
const FIT_ITERATIONS: usize = 100;
const FIT_TOLERANCE: f64 = 1e-6;
const RECIPROCITY_TOLERANCE: f64 = 1e-6;
const ENFORCEMENT_ITERATIONS: usize = 50;
const DEFAULT_NAME: &str = "sparam_fit";

#[derive(Debug)]
struct Options {
    input: PathBuf,
    deck: PathBuf,
    report: PathBuf,
    name: String,
    /// Real poles and conjugate pairs; `None` searches.
    order: Option<(usize, usize)>,
}

/// Why nothing was written: exit status and message.
#[derive(Debug)]
pub struct Failure {
    pub status: u8,
    pub message: String,
    /// Whether the usage text helps.
    pub usage: bool,
}

/// A bad input file or output path.
fn input_failure(message: impl Into<String>) -> Failure {
    Failure {
        status: 2,
        message: message.into(),
        usage: false,
    }
}

/// A model that could not be made from a usable input.
fn model_failure(message: String) -> Failure {
    Failure {
        status: 1,
        message,
        usage: false,
    }
}

fn parse(arguments: &[OsString]) -> Result<Options, String> {
    let mut arguments = arguments.iter();
    let (mut input, mut deck, mut report) = (None, None, None);
    let (mut real_poles, mut pole_pairs) = (None, None);
    let mut name = DEFAULT_NAME.to_owned();
    while let Some(argument) = arguments.next() {
        let option = argument.to_str().unwrap_or_default();
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{option} needs a value"))
        };
        let count = |text: &OsString| {
            text.to_str()
                .and_then(|text| text.parse::<usize>().ok())
                .ok_or_else(|| {
                    format!("`{}` is not a non-negative integer", text.to_string_lossy())
                })
        };
        match option {
            "-o" | "--output" => deck = Some(PathBuf::from(value()?)),
            "--report" => report = Some(PathBuf::from(value()?)),
            "--real-poles" => real_poles = Some(count(value()?)?),
            "--pole-pairs" => pole_pairs = Some(count(value()?)?),
            "--name" => name = value()?.to_string_lossy().into_owned(),
            _ if argument.as_encoded_bytes().starts_with(b"-") => {
                return Err(format!("unknown option `{}`", argument.to_string_lossy()));
            }
            _ => {
                if input.replace(PathBuf::from(argument)).is_some() {
                    return Err("more than one input file".to_owned());
                }
            }
        }
    }
    let order = match (real_poles, pole_pairs) {
        (None, None) => None,
        (real, pairs) => Some((real.unwrap_or(0), pairs.unwrap_or(0))),
    };
    Ok(Options {
        input: input.ok_or("missing input file")?,
        deck: deck.ok_or("missing -o <out.sp>")?,
        report: report.ok_or("missing --report <fit.json>")?,
        name,
        order,
    })
}

/// A model that passed every step.
struct Candidate {
    real_poles: usize,
    conjugate_pairs: usize,
    fit_iterations: usize,
    enforcement: EnforcementResult,
    deck: String,
    passivity_tolerance: f64,
    errors: Errors,
}

/// How far a candidate got; the furthest failure of a search is reported.
enum Rejection {
    /// No other order can succeed either.
    Input(Failure),
    /// This order and every higher one need more samples.
    TooFewSamples(String),
    Fit(String),
    Repair(String),
    Accuracy(f64),
    Synthesis(String),
}

impl Rejection {
    fn rank(&self) -> u8 {
        match self {
            Self::Input(_) => 5,
            Self::Accuracy(_) => 4,
            Self::Synthesis(_) => 3,
            Self::Repair(_) => 2,
            Self::Fit(_) => 1,
            Self::TooFewSamples(_) => 0,
        }
    }

    /// Whether `self` says more than `other`.
    fn supersedes(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Accuracy(a), Self::Accuracy(b)) => a < b,
            _ => self.rank() > other.rank(),
        }
    }

    fn into_failure(self) -> Failure {
        match self {
            Self::Input(failure) => failure,
            Self::TooFewSamples(message) | Self::Fit(message) => {
                model_failure(format!("the fit failed: {message}"))
            }
            Self::Repair(message) => {
                model_failure(format!("passivity enforcement failed: {message}"))
            }
            Self::Accuracy(error) => model_failure(format!(
                "the final RMS S error {error:e} is above {MAX_RMS_S_ERROR}"
            )),
            Self::Synthesis(message) => model_failure(format!("unsupported synthesis: {message}")),
        }
    }
}

fn attempt(
    network: &Network,
    name: &str,
    real_poles: usize,
    conjugate_pairs: usize,
) -> Result<Candidate, Rejection> {
    let settings = FitSettings {
        real_poles,
        conjugate_pairs,
        max_iterations: FIT_ITERATIONS,
        tolerance: FIT_TOLERANCE,
        reciprocity_tolerance: RECIPROCITY_TOLERANCE,
    };
    let fit = fit_scattering(network, &settings).map_err(|error| match error {
        FitError::NonReciprocal { .. } | FitError::Network(_) | FitError::DegenerateBand { .. } => {
            Rejection::Input(input_failure(format!(
                "the input cannot be fitted: {error}"
            )))
        }
        FitError::TooFewSamples { .. } => Rejection::TooFewSamples(error.to_string()),
        _ => Rejection::Fit(error.to_string()),
    })?;
    let enforcement = enforce_passivity(
        fit.model(),
        network,
        &EnforcementSettings {
            max_iterations: ENFORCEMENT_ITERATIONS,
        },
    )
    .map_err(|error| Rejection::Repair(error.to_string()))?;
    let max_frequency = network.frequencies().iter().copied().fold(0.0, f64::max);
    let realized =
        realize_subcircuit(enforcement.model(), name, max_frequency).map_err(|error| {
            if matches!(error, SpiceError::Name(_)) {
                Rejection::Input(input_failure(error.to_string()))
            } else {
                Rejection::Synthesis(error.to_string())
            }
        })?;
    let errors = errors_of(&realized.model, network).map_err(Rejection::Synthesis)?;
    // A NaN fails this test too.
    let accurate = errors.rms_s <= MAX_RMS_S_ERROR;
    if !accurate {
        return Err(Rejection::Accuracy(errors.rms_s));
    }
    Ok(Candidate {
        real_poles,
        conjugate_pairs,
        fit_iterations: fit.iterations(),
        enforcement,
        deck: realized.text,
        passivity_tolerance: realized.passivity.tolerance,
        errors,
    })
}

/// The chosen model and the number of orders tried.
fn choose(network: &Network, options: &Options) -> Result<(Candidate, usize), Failure> {
    if let Some((real_poles, pairs)) = options.order {
        return attempt(network, &options.name, real_poles, pairs)
            .map(|candidate| (candidate, 1))
            .map_err(Rejection::into_failure);
    }
    let orders = (1..=MAX_AUTO_ORDER).flat_map(|order| {
        let real_only = (order > 1).then_some((order, 0));
        std::iter::once((order % 2, order / 2)).chain(real_only)
    });
    let mut best: Option<Candidate> = None;
    let mut rejection: Option<Rejection> = None;
    let mut tried = 0;
    for (real_poles, pairs) in orders {
        tried += 1;
        match attempt(network, &options.name, real_poles, pairs) {
            Ok(candidate) => {
                let done = candidate.errors.rms_s <= TARGET_RMS_S_ERROR;
                if best
                    .as_ref()
                    .is_none_or(|b| candidate.errors.rms_s < b.errors.rms_s)
                {
                    best = Some(candidate);
                }
                if done {
                    break;
                }
            }
            Err(Rejection::Input(failure)) => return Err(failure),
            Err(new) => {
                let stop = matches!(new, Rejection::TooFewSamples(_));
                if rejection.as_ref().is_none_or(|old| new.supersedes(old)) {
                    rejection = Some(new);
                }
                if stop {
                    break;
                }
            }
        }
    }
    match (best, rejection) {
        (Some(candidate), _) => Ok((candidate, tried)),
        (None, Some(rejection)) => Err(rejection.into_failure()),
        (None, None) => Err(model_failure("no fit order was tried".to_owned())),
    }
}

/// RMS and maximum of a sequence of non-negative errors.
#[derive(Debug, Default, Clone, Copy)]
struct Statistic {
    sum_of_squares: f64,
    max: f64,
    count: usize,
}

impl Statistic {
    fn add(&mut self, error: f64) {
        self.sum_of_squares += error * error;
        // Unlike `f64::max`, keeps a NaN.
        if error.is_nan() || error > self.max {
            self.max = error;
        }
        self.count += 1;
    }

    fn rms(&self) -> f64 {
        (self.sum_of_squares / self.count as f64).sqrt()
    }

    fn json(&self) -> Value {
        if self.count == 0 {
            json!({"rms": null, "max": null})
        } else {
            json!({"rms": self.rms(), "max": self.max})
        }
    }
}

#[derive(Debug)]
struct Errors {
    rms_s: f64,
    max_s: f64,
    magnitude_db: Statistic,
    phase_deg: Statistic,
    excluded: usize,
}

/// A phase difference in degrees, moved into `(−180, 180]`.
fn wrap_degrees(degrees: f64) -> f64 {
    let wrapped = degrees.rem_euclid(360.0);
    if wrapped > 180.0 {
        wrapped - 360.0
    } else {
        wrapped
    }
}

/// The metrics of the module documentation over pairs of sample and model S.
fn compare<'a>(pairs: impl Iterator<Item = (&'a ComplexMatrix, ComplexMatrix)>) -> Errors {
    let mut linear = Statistic::default();
    let mut magnitude_db = Statistic::default();
    let mut phase_deg = Statistic::default();
    let mut excluded = 0;
    for (sample, model) in pairs {
        for (&expected, &actual) in sample.iter().zip(model.iter()) {
            linear.add((actual - expected).norm());
            if expected.norm() < MAGNITUDE_FLOOR || actual.norm() < MAGNITUDE_FLOOR {
                excluded += 1;
                continue;
            }
            magnitude_db.add((20.0 * (actual.norm().log10() - expected.norm().log10())).abs());
            phase_deg.add(wrap_degrees((actual.arg() - expected.arg()).to_degrees()).abs());
        }
    }
    Errors {
        rms_s: linear.rms(),
        max_s: linear.max,
        magnitude_db,
        phase_deg,
        excluded,
    }
}

fn errors_of(model: &RationalAdmittance, network: &Network) -> Result<Errors, String> {
    let scattering = network
        .frequencies()
        .iter()
        .map(|&hertz| y_to_s(&model.evaluate(hertz), network.reference_impedances()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("the model has no S matrix at some sample: {error}"))?;
    Ok(compare(network.matrices().iter().zip(scattering)))
}

fn report_json(network: &Network, options: &Options, chosen: &Candidate, tried: usize) -> Value {
    let references = network.reference_impedances();
    let model = chosen.enforcement.model();
    let real = model.poles().iter().filter(|pole| pole.im == 0.0).count();
    let errors = &chosen.errors;
    json!({
        "schema_version": SCHEMA_VERSION,
        "command": "fit",
        "ports": network.port_count(),
        "samples": network.sample_count(),
        "subcircuit": options.name,
        "references_ohm": {
            "total": references.len(),
            "truncated": references.len() > MAX_REFERENCES,
            "items": &references[..references.len().min(MAX_REFERENCES)],
        },
        "order": {
            "selection": if options.order.is_some() { "requested" } else { "automatic" },
            "candidates_tried": tried,
            "real_poles": chosen.real_poles,
            "conjugate_pairs": chosen.conjugate_pairs,
            "order": model.poles().len(),
            // Pole relocation may change the split.
            "model_real_poles": real,
            "model_conjugate_pairs": (model.poles().len() - real) / 2,
            "fit_iterations": chosen.fit_iterations,
        },
        "passivity": {
            // `realize_subcircuit` requires the realized model to pass.
            "verdict": "passive",
            "tolerance": chosen.passivity_tolerance,
        },
        "enforcement": {
            "iterations": chosen.enforcement.iterations(),
            "rms_s_before": chosen.enforcement.original_rms_error(),
        },
        "errors": {
            "rms_s": errors.rms_s,
            "max_s": errors.max_s,
            "rms_s_limit": MAX_RMS_S_ERROR,
            "magnitude_db": errors.magnitude_db.json(),
            "phase_deg": errors.phase_deg.json(),
            "magnitude_floor": MAGNITUDE_FLOOR,
            "compared_entries": errors.magnitude_db.count,
            "excluded_entries": errors.excluded,
        },
    })
}

fn check_outputs(options: &Options) -> Result<[Option<fs::Permissions>; 2], Failure> {
    let permissions = |output: &Path| {
        if same_file(output, &options.input) {
            return Err(input_failure(format!(
                "{} would overwrite the input",
                output.display()
            )));
        }
        match fs::symlink_metadata(output) {
            Ok(metadata) if metadata.is_file() => Ok(Some(metadata.permissions())),
            Ok(_) => Err(input_failure(format!(
                "{} exists and is not a regular file",
                output.display()
            ))),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(cannot_write(output, &error)),
        }
    };
    let outputs = [permissions(&options.deck)?, permissions(&options.report)?];
    if same_file(&options.deck, &options.report) {
        return Err(same_output());
    }
    Ok(outputs)
}

fn same_output() -> Failure {
    input_failure("-o and --report name the same file")
}

fn cannot_write(path: &Path, error: &io::Error) -> Failure {
    input_failure(publish::cannot_write(path, error))
}

fn write_outputs(options: &Options, deck: &str, report: &str) -> Result<(), Failure> {
    let (deck_directory, other_directory) =
        lock_directories(&options.deck, Some(&options.report)).map_err(input_failure)?;
    let report_directory = &other_directory.as_ref().unwrap_or(&deck_directory).0;

    // Recheck after acquiring both locks. Another fit may have published a
    // pair while this one was searching for a model.
    let [deck_permissions, report_permissions] = check_outputs(options)?;
    let deck_vacant = deck_permissions.is_none();
    let report_vacant = report_permissions.is_none();
    stage(&deck_directory.0.join(STAGED_FIRST), deck, deck_permissions)
        .map_err(|error| cannot_write(&options.deck, &error))?;
    stage(
        &report_directory.join(STAGED_SECOND),
        report,
        report_permissions,
    )
    .map_err(|error| cannot_write(&options.report, &error))?;

    let mut deck = Destination::reserve(&options.deck, deck_vacant)
        .map_err(|error| cannot_write(&options.deck, &error))?;
    let mut report = Destination::reserve(&options.report, report_vacant).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists && same_file(&options.deck, &options.report)
        {
            same_output()
        } else {
            cannot_write(&options.report, &error)
        }
    })?;
    commit(
        &mut deck,
        &deck_directory.0,
        Some((&mut report, report_directory)),
    )
    .map_err(input_failure)
}

/// `sparam fit` with the arguments after the command name.
pub fn run(arguments: &[OsString]) -> Result<(), Failure> {
    let options = parse(arguments).map_err(|message| Failure {
        status: 2,
        message,
        usage: true,
    })?;
    check_outputs(&options)?;
    let network = read_file(&options.input, None)
        .map_err(|error| input_failure(error.to_string()))?
        .network;
    let (chosen, tried) = choose(&network, &options)?;
    let mut report = report_json(&network, &options, &chosen, tried).to_string();
    report.push('\n');
    write_outputs(&options, &chosen.deck, &report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::publish::OutputDirectory;
    use sparam::network::Complex;

    fn entries(values: &[Complex<f64>]) -> ComplexMatrix {
        ComplexMatrix::from_column_slice(values.len(), 1, values)
    }

    fn polar(magnitude: f64, degrees: f64) -> Complex<f64> {
        Complex::from_polar(magnitude, degrees.to_radians())
    }

    #[test]
    fn phase_differences_wrap_into_a_half_open_interval() {
        for (input, expected) in [
            (0.0, 0.0),
            (180.0, 180.0),
            (-180.0, 180.0),
            (181.0, -179.0),
            (-181.0, 179.0),
            (358.0, -2.0),
            (-358.0, 2.0),
        ] {
            assert_eq!(wrap_degrees(input), expected, "{input}");
        }
        let sample = entries(&[polar(0.5, 179.0)]);
        let errors = compare(std::iter::once((&sample, entries(&[polar(0.5, -179.0)]))));
        assert!((errors.phase_deg.max - 2.0).abs() < 1e-9);
    }

    #[test]
    fn entries_near_zero_have_no_db_or_phase_error() {
        let zero = Complex::new(0.0, 0.0);
        let below = 0.5 * MAGNITUDE_FLOOR;
        let sample = entries(&[zero, polar(below, 0.0), polar(0.5, 0.0), polar(0.5, 0.0)]);
        let model = entries(&[zero, polar(0.5, 90.0), zero, polar(0.25, 0.0)]);
        let errors = compare(std::iter::once((&sample, model)));
        assert_eq!(errors.excluded, 3);
        assert_eq!(errors.magnitude_db.count, 1);
        assert!((errors.magnitude_db.max - 20.0 * 2f64.log10()).abs() < 1e-9);
        assert_eq!(errors.phase_deg.max, 0.0);
        // The linear error still covers every entry.
        assert!(errors.max_s > 0.49);

        let sample = entries(&[zero]);
        let errors = compare(std::iter::once((&sample, entries(&[zero]))));
        assert_eq!(
            errors.magnitude_db.json(),
            json!({"rms": null, "max": null})
        );
        assert_eq!(errors.phase_deg.json(), json!({"rms": null, "max": null}));
        assert_eq!(errors.rms_s, 0.0);
    }

    #[test]
    fn a_second_writer_sharing_an_output_cannot_publish() {
        let directory =
            std::env::temp_dir().join(format!("sparam-lock-test-{}", std::process::id()));
        let other_directory = directory.join("other");
        fs::create_dir_all(&other_directory).unwrap();
        let options = Options {
            input: directory.join("in.s1p"),
            deck: directory.join("out.sp"),
            report: other_directory.join("fit.json"),
            name: DEFAULT_NAME.to_owned(),
            order: None,
        };
        fs::write(&options.deck, "old deck").unwrap();
        fs::write(&options.report, "old report").unwrap();

        let lock = OutputDirectory::lock(&options.report).unwrap();
        let failure = write_outputs(&options, "new deck", "new report").unwrap_err();
        assert!(failure.message.contains("output directory is locked"));
        assert_eq!(fs::read_to_string(&options.deck).unwrap(), "old deck");
        assert_eq!(fs::read_to_string(&options.report).unwrap(), "old report");
        // Dropping the first lock after a failed second acquisition lets a
        // later writer publish to both paths.
        drop(lock);
        write_outputs(&options, "new deck", "new report").unwrap();
        assert_eq!(fs::read_to_string(&options.deck).unwrap(), "new deck");
        assert_eq!(fs::read_to_string(&options.report).unwrap(), "new report");
        fs::remove_dir_all(directory).unwrap();
    }
}
