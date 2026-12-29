//! `sparam fit`: Touchstone samples to a verified passive SPICE subcircuit and
//! a JSON report.
//!
//! # Steps
//!
//! The default `--formulation admittance` fits a reciprocal admittance and
//! requires finite Y at every sample and a realizable capacitance matrix.
//! `--formulation scattering` fits every S entry directly, including
//! nonreciprocal networks and ideal throughs. It uses the input's per-port
//! references and verifies the power-wave gain from DC through infinity.
//! Both paths enforce passivity and compare the emitted circuit with the
//! original samples. `enforcement.rms_s_before` measures the fit before repair.
//! `passivity.tolerance` is in siemens for admittance and is an absolute
//! tolerance on the largest singular value of S for scattering.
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
//! `.sparam-fit.lock` and any staged or backed-up files for recovery.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparam::network::{y_to_s, ComplexMatrix, Network};
use sparam::passivity::scattering::GAIN_TOLERANCE;
use sparam::passivity::{enforce_passivity, enforce_scattering_passivity, EnforcementSettings};
use sparam::spice::{realize_scattering_subcircuit, realize_subcircuit, SpiceError};
use sparam::touchstone::read_file;
use sparam::vecfit::{
    fit_scattering, fit_scattering_direct, FitError, FitSettings, RationalAdmittance,
    RationalScattering, Reciprocity,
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

#[derive(Debug, Clone, Copy)]
enum Formulation {
    Admittance,
    Scattering,
}

impl Formulation {
    fn as_str(self) -> &'static str {
        match self {
            Self::Admittance => "admittance",
            Self::Scattering => "scattering",
        }
    }
}

#[derive(Debug)]
struct Options {
    input: PathBuf,
    deck: PathBuf,
    report: PathBuf,
    name: String,
    formulation: Formulation,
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
    let mut formulation = Formulation::Admittance;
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
            "--formulation" => {
                formulation = match value()?.to_str() {
                    Some("admittance") => Formulation::Admittance,
                    Some("scattering") => Formulation::Scattering,
                    _ => return Err("--formulation must be admittance or scattering".into()),
                };
            }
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
        formulation,
        order,
    })
}

/// A model that passed every step.
struct Candidate {
    settings: FitSettings,
    model_real_poles: usize,
    fit_iterations: usize,
    enforcement_iterations: usize,
    rms_s_before: f64,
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

impl From<FitError> for Rejection {
    fn from(error: FitError) -> Self {
        match error {
            FitError::NonReciprocal { .. }
            | FitError::Network(_)
            | FitError::DegenerateBand { .. } => Rejection::Input(input_failure(format!(
                "the input cannot be fitted: {error}"
            ))),
            FitError::TooFewSamples { .. } => Rejection::TooFewSamples(error.to_string()),
            _ => Rejection::Fit(error.to_string()),
        }
    }
}

impl From<SpiceError> for Rejection {
    fn from(error: SpiceError) -> Self {
        match error {
            SpiceError::Name(_) => Rejection::Input(input_failure(error.to_string())),
            _ => Rejection::Synthesis(error.to_string()),
        }
    }
}

fn admittance_candidate(
    network: &Network,
    name: &str,
    settings: FitSettings,
) -> Result<Candidate, Rejection> {
    let fit = fit_scattering(network, &settings)?;
    let enforcement = enforce_passivity(
        fit.model(),
        network,
        &EnforcementSettings {
            max_iterations: ENFORCEMENT_ITERATIONS,
        },
    )
    .map_err(|error| Rejection::Repair(error.to_string()))?;
    let max_frequency = network.frequencies().iter().copied().fold(0.0, f64::max);
    let realized = realize_subcircuit(enforcement.model(), name, max_frequency)?;
    let errors = admittance_errors(&realized.model, network).map_err(Rejection::Synthesis)?;
    Ok(Candidate {
        settings,
        model_real_poles: fit.model().poles().iter().filter(|p| p.im == 0.0).count(),
        fit_iterations: fit.iterations(),
        enforcement_iterations: enforcement.iterations(),
        rms_s_before: enforcement.original_rms_error(),
        deck: realized.text,
        passivity_tolerance: realized.passivity.tolerance,
        errors,
    })
}

fn scattering_candidate(
    network: &Network,
    name: &str,
    settings: FitSettings,
) -> Result<Candidate, Rejection> {
    let fit = fit_scattering_direct(network, &settings, Reciprocity::General)?;
    let enforcement =
        enforce_scattering_passivity(fit.model(), network.frequencies(), ENFORCEMENT_ITERATIONS)
            .map_err(|error| Rejection::Repair(error.to_string()))?;
    let realized = realize_scattering_subcircuit(&enforcement.model, name)?;
    Ok(Candidate {
        settings,
        model_real_poles: fit.model().poles().iter().filter(|p| p.im == 0.0).count(),
        fit_iterations: fit.iterations(),
        enforcement_iterations: enforcement.iterations,
        rms_s_before: scattering_errors(fit.model(), network).rms_s,
        deck: realized.text,
        passivity_tolerance: GAIN_TOLERANCE,
        errors: scattering_errors(&realized.model, network),
    })
}

fn attempt(
    network: &Network,
    options: &Options,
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
    let candidate = match options.formulation {
        Formulation::Admittance => admittance_candidate(network, &options.name, settings)?,
        Formulation::Scattering => scattering_candidate(network, &options.name, settings)?,
    };
    // A NaN fails this test too.
    if candidate.errors.rms_s <= MAX_RMS_S_ERROR {
        Ok(candidate)
    } else {
        Err(Rejection::Accuracy(candidate.errors.rms_s))
    }
}

/// The chosen model and the number of orders tried.
fn choose(network: &Network, options: &Options) -> Result<(Candidate, usize), Failure> {
    if let Some((real_poles, pairs)) = options.order {
        return attempt(network, options, real_poles, pairs)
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
        match attempt(network, options, real_poles, pairs) {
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

fn admittance_errors(model: &RationalAdmittance, network: &Network) -> Result<Errors, String> {
    let scattering = network
        .frequencies()
        .iter()
        .map(|&hertz| y_to_s(&model.evaluate(hertz), network.reference_impedances()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("the model has no S matrix at some sample: {error}"))?;
    Ok(compare(network.matrices().iter().zip(scattering)))
}

fn scattering_errors(model: &RationalScattering, network: &Network) -> Errors {
    let scattering = network.frequencies().iter().map(|&f| model.evaluate(f));
    compare(network.matrices().iter().zip(scattering))
}

fn report_json(network: &Network, options: &Options, chosen: &Candidate, tried: usize) -> Value {
    let references = network.reference_impedances();
    let order = chosen.settings.real_poles + 2 * chosen.settings.conjugate_pairs;
    let errors = &chosen.errors;
    json!({
        "schema_version": SCHEMA_VERSION,
        "command": "fit",
        "formulation": options.formulation.as_str(),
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
            "real_poles": chosen.settings.real_poles,
            "conjugate_pairs": chosen.settings.conjugate_pairs,
            "order": order,
            // Pole relocation may change the split.
            "model_real_poles": chosen.model_real_poles,
            "model_conjugate_pairs": (order - chosen.model_real_poles) / 2,
            "fit_iterations": chosen.fit_iterations,
        },
        "passivity": {
            // Both emitters verify the realized model.
            "verdict": "passive",
            "tolerance": chosen.passivity_tolerance,
        },
        "enforcement": {
            "iterations": chosen.enforcement_iterations,
            "rms_s_before": chosen.rms_s_before,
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

/// Where a path leads, for telling whether two name the same file.
fn resolve(path: &Path) -> PathBuf {
    if let Ok(resolved) = fs::canonicalize(path) {
        return resolved;
    }
    match (fs::canonicalize(parent(path)), path.file_name()) {
        (Ok(directory), Some(name)) => directory.join(name),
        _ => path.to_owned(),
    }
}

fn parent(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(a), Ok(b)) = (fs::metadata(a), fs::metadata(b)) {
            return (a.dev(), a.ino()) == (b.dev(), b.ino());
        }
    }
    resolve(a) == resolve(b)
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
    input_failure(format!("cannot write {}: {error}", path.display()))
}

const STAGED_DECK: &str = "deck.new";
const STAGED_REPORT: &str = "report.new";
const BACKUP_DECK: &str = "deck.old";

/// Creating a directory is exclusive, including through another path to the
/// same parent. The lock also provides private staging on the destination
/// filesystem, even when the two outputs are on different filesystems.
struct OutputDirectory(PathBuf);

impl OutputDirectory {
    fn lock(destination: &Path) -> Result<Self, Failure> {
        let path = parent(destination).join(".sparam-fit.lock");
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt as _;

            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        builder.create(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                input_failure(format!(
                    "cannot write {}: output directory is locked ({})",
                    destination.display(),
                    path.display()
                ))
            } else {
                cannot_write(destination, &error)
            }
        })?;
        Ok(Self(path))
    }
}

impl Drop for OutputDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join(STAGED_DECK));
        let _ = fs::remove_file(self.0.join(STAGED_REPORT));
        // A backup is retained if restoring it failed.
        let _ = fs::remove_dir(&self.0);
    }
}

fn stage(path: &Path, text: &str, permissions: Option<fs::Permissions>) -> io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(text.as_bytes())?;
    if let Some(permissions) = permissions {
        file.set_permissions(permissions)?;
    }
    file.sync_all()
}

/// An output name held through publication. Vacant names are claimed with
/// create_new so their distinctness follows the destination filesystem's
/// naming rules, even when there was no file to compare at preflight.
struct Destination<'a> {
    path: &'a Path,
    remove_on_drop: bool,
}

impl<'a> Destination<'a> {
    fn reserve(path: &'a Path, vacant: bool) -> io::Result<Self> {
        if vacant {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                options.mode(0o600);
            }
            options.open(path)?;
        }
        Ok(Self {
            path,
            remove_on_drop: vacant,
        })
    }
}

impl Drop for Destination<'_> {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = fs::remove_file(self.path);
        }
    }
}

/// Publish both staged files under the directory locks, restoring the deck
/// if the report cannot be published.
fn commit(
    deck: &mut Destination<'_>,
    deck_directory: &Path,
    report: &mut Destination<'_>,
    report_directory: &Path,
) -> Result<(), Failure> {
    let backup = deck_directory.join(BACKUP_DECK);
    let had_deck = !deck.remove_on_drop;
    if had_deck {
        fs::rename(deck.path, &backup).map_err(|error| cannot_write(deck.path, &error))?;
    }
    let publish = |directory: &Path, name: &str, destination: &Path| {
        fs::rename(directory.join(name), destination)
            .map_err(|error| cannot_write(destination, &error))
    };
    let result = publish(deck_directory, STAGED_DECK, deck.path)
        .and_then(|()| publish(report_directory, STAGED_REPORT, report.path));
    match result {
        Ok(()) => {
            deck.remove_on_drop = false;
            report.remove_on_drop = false;
            if had_deck {
                let _ = fs::remove_file(backup);
            }
            Ok(())
        }
        Err(mut failure) => {
            if had_deck {
                if let Err(error) = fs::rename(&backup, deck.path) {
                    failure.message.push_str(&format!(
                        "; {} could not be restored: {error}; its contents are in {}",
                        deck.path.display(),
                        backup.display()
                    ));
                }
            }
            Err(failure)
        }
    }
}

fn write_outputs(options: &Options, deck: &str, report: &str) -> Result<(), Failure> {
    let deck_directory = OutputDirectory::lock(&options.deck)?;
    let other_directory = if same_file(parent(&options.deck), parent(&options.report)) {
        None
    } else {
        Some(OutputDirectory::lock(&options.report)?)
    };
    let report_directory = &other_directory.as_ref().unwrap_or(&deck_directory).0;

    // Recheck after acquiring both locks. Another fit may have published a
    // pair while this one was searching for a model.
    let [deck_permissions, report_permissions] = check_outputs(options)?;
    let deck_vacant = deck_permissions.is_none();
    let report_vacant = report_permissions.is_none();
    stage(&deck_directory.0.join(STAGED_DECK), deck, deck_permissions)
        .map_err(|error| cannot_write(&options.deck, &error))?;
    stage(
        &report_directory.join(STAGED_REPORT),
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
    commit(&mut deck, &deck_directory.0, &mut report, report_directory)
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
            formulation: Formulation::Admittance,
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

    #[test]
    fn a_vacant_name_can_only_be_reserved_once() {
        let directory =
            std::env::temp_dir().join(format!("sparam-reservation-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let deck = directory.join("result.sp");
        let alias = directory.join(".").join("result.sp");
        let reservation = Destination::reserve(&deck, true).unwrap();
        let Err(error) = Destination::reserve(&alias, true) else {
            panic!("an alias of a reserved name was reserved again");
        };
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        drop(reservation);
        assert!(!deck.exists());
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn a_failed_second_rename_undoes_the_first() {
        let directory =
            std::env::temp_dir().join(format!("sparam-commit-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let deck = directory.join("out.sp");
        let report = directory.join("fit.json");
        for (old_deck, old_report) in [
            (Some("old deck"), Some("old report")),
            (None, Some("old report")),
            (Some("old deck"), None),
            (None, None),
        ] {
            if let Some(text) = old_deck {
                fs::write(&deck, text).unwrap();
            }
            if let Some(text) = old_report {
                fs::write(&report, text).unwrap();
            }
            {
                let lock = OutputDirectory::lock(&deck).unwrap();
                let mut deck = Destination::reserve(&deck, old_deck.is_none()).unwrap();
                let mut report = Destination::reserve(&report, old_report.is_none()).unwrap();
                stage(&lock.0.join(STAGED_DECK), "new deck", None).unwrap();
                // There is no staged report, so its rename fails.
                let failure = commit(&mut deck, &lock.0, &mut report, &lock.0).unwrap_err();
                assert!(failure.message.contains("fit.json"), "{}", failure.message);
            }
            assert_eq!(fs::read_to_string(&deck).ok().as_deref(), old_deck);
            assert_eq!(fs::read_to_string(&report).ok().as_deref(), old_report);
            let files = usize::from(old_deck.is_some()) + usize::from(old_report.is_some());
            assert_eq!(fs::read_dir(&directory).unwrap().count(), files);
            if old_deck.is_some() {
                fs::remove_file(&deck).unwrap();
            }
            if old_report.is_some() {
                fs::remove_file(&report).unwrap();
            }
        }
        fs::remove_dir_all(&directory).unwrap();
    }
}
