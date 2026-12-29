//! Touchstone 1.x and 2.0 (`.sNp`, `.ts`) reader and writer.
//!
//! [`parse`], [`parse_declared`] and [`read_file`] turn a file into a
//! [`Touchstone`]: a [`Network`] in hertz with one reference impedance per port
//! and complex S matrices, plus any two-port noise data. [`write_string`] and
//! [`write_file`] do the reverse, always as S data, in the version chosen by
//! [`WriteOptions::version`]. A file is read as 2.0 if its first line that is
//! not blank or a comment is a `[Version]` keyword, and as 1.x otherwise.
//!
//! # Version 1.x
//!
//! Implemented from the IBIS *Touchstone File Format Specification*, version
//! 2.1. "1.x" covers what it calls version 1.0 (`R n`) and version 1.1
//! (`R n1 … np`). The sections used are:
//!
//! * "Comment Lines": `!` starts a comment, also after data on a line.
//! * "Option Line": `# <unit> <parameter> <format> R <n…>`, case-insensitive,
//!   defaulting to `GHz S MA R 50`. It precedes the data; later option lines
//!   are ignored. Parameters come in any order, except that the multi-value
//!   `R n1 … np` form is last and has one value per port.
//! * "Single-Ended Network Parameter Data": frequencies increase. One- and
//!   two-port records are one line each, the two-port order being
//!   `N11 N21 N12 N22`. For three or more ports the matrix is row-major, each
//!   row starts on a new line and a line holds at most four pairs.
//! * "Noise Parameter Data": two-port only, five values per line, frequencies
//!   increasing, the first one no higher than the highest network frequency.
//!
//! DB is `20·log10|x|` and all angles are degrees.
//!
//! Y and Z data in 1.x files are normalized to the reference resistance, as
//! `Y·R` and `Z/R`. The normalized matrix converts to S with unit references,
//! and the network keeps `R` as its reference. The specification gives no
//! element-wise normalization for unequal per-port references, so Y and Z data
//! with those are rejected.
//!
//! # Version 2.0
//!
//! Implemented from the IBIS *Touchstone File Format Specification*, version
//! 2.0, sections "General Syntax Rules and Guidelines", "[Version]", "Option
//! Line", "[Number of Ports]", "[Two-Port Data Order]", "[Number of
//! Frequencies]", "[Number of Noise Frequencies]", "[Reference]", "[Matrix
//! Format]", "[Network Data]", "Single-Ended Network Parameter Data", "[Noise
//! Data]", "Noise Parameter Data", "[End]" and "[Begin Information], [End
//! Information]". It differs from 1.x as follows:
//!
//! * Keywords are case-insensitive, and a space or a dash separates their words.
//!   The option line follows `[Version]`, and `[Number of Ports]` is the first
//!   keyword after it. The other header keywords come in any order before
//!   `[Network Data]`, each at most once. `[End]` closes the file.
//! * `[Two-Port Data Order]` is required for two ports and not permitted
//!   otherwise. Examples 19 and 20 of the specification omit it in a two-port
//!   file; this reader follows the rule text and rejects that.
//! * A record is `2n²+1` values on any number of lines, and each frequency
//!   starts a new line.
//! * The option line takes a single `R`. `[Reference]` overrides it with one
//!   value per port, and may span lines.
//! * **Y and Z data are not normalized**: they are siemens and ohms, whatever
//!   the references, which may be unequal.
//! * **Noise resistance is not normalized**: it is in ohms. The optimum noise
//!   reflection coefficient is relative to the option-line `R`, which
//!   `[Reference]` does not change. It is converted to the port 1 reference on
//!   reading (see [`NoisePoint::gamma_opt`]), and the writer puts the port 1
//!   reference on the option line.
//! * The information block is skipped.
//!
//! # Not supported
//!
//! H and G parameters, `[Matrix Format]` `Lower` and `Upper`,
//! `[Mixed-Mode Order]`, other keywords and other `[Version]` values are
//! reported as [`TouchstoneError::Unsupported`], as are version 2.0 keywords in
//! a 1.x file.

use std::f64::consts::PI;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};

use crate::network::{y_to_s, z_to_s, Complex, ComplexMatrix, Network, NetworkError};

mod v2;

/// The dB value written for a zero entry. `10^(−10000/20)` is zero in `f64`, so
/// the entry reads back exactly.
const ZERO_DB: f64 = -10_000.0;

/// Largest number of value pairs on one line of a 1.x file.
const PAIRS_PER_LINE: usize = 4;

/// How the two numbers of a complex entry are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    /// Real and imaginary parts.
    #[default]
    Ri,
    /// Magnitude and angle in degrees.
    Ma,
    /// `20·log10` of the magnitude, and angle in degrees.
    Db,
}

/// The unit of the frequency column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrequencyUnit {
    /// Hertz.
    #[default]
    Hz,
    /// Kilohertz.
    KHz,
    /// Megahertz.
    MHz,
    /// Gigahertz.
    GHz,
}

impl FrequencyUnit {
    fn hertz(self) -> f64 {
        match self {
            Self::Hz => 1.0,
            Self::KHz => 1e3,
            Self::MHz => 1e6,
            Self::GHz => 1e9,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hz => "Hz",
            Self::KHz => "kHz",
            Self::MHz => "MHz",
            Self::GHz => "GHz",
        }
    }
}

/// The Touchstone version of a written file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Version {
    /// Version 1.0, or 1.1 (`R n1 … np`) for unequal references.
    #[default]
    V1,
    /// Version 2.0, with unequal references in `[Reference]`.
    V2,
}

/// Noise parameters of a two-port at one frequency, with port 1 as the source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoisePoint {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Minimum noise figure in dB.
    pub nf_min_db: f64,
    /// Source reflection coefficient giving the minimum noise figure, relative
    /// to the reference impedance of port 1. Renormalizing the network does not
    /// change this value; the caller has to, with
    /// [`renormalize_noise_point`](crate::network::noise::renormalize_noise_point).
    pub gamma_opt: Complex<f64>,
    /// Effective noise resistance in ohms (not normalized).
    pub rn_ohms: f64,
}

/// The contents of a Touchstone file.
#[derive(Debug, Clone, PartialEq)]
pub struct Touchstone {
    /// Network data as S parameters.
    pub network: Network,
    /// Noise data in file order; empty if there is none.
    pub noise: Vec<NoisePoint>,
}

impl From<Network> for Touchstone {
    fn from(network: Network) -> Self {
        Self {
            network,
            noise: Vec::new(),
        }
    }
}

/// Choices made when writing a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WriteOptions {
    /// Number format of the network data. Noise data has its own fixed format.
    pub format: Format,
    /// Unit of the frequency column.
    pub unit: FrequencyUnit,
    /// Version of the file.
    pub version: Version,
}

/// Why a file could not be read or written. Line numbers are 1-based.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TouchstoneError {
    /// The file system refused the read or write.
    Io {
        /// The file.
        path: PathBuf,
        /// The operating system's message.
        message: String,
    },
    /// No port count was given, the file name does not end in `.sNp` and the
    /// file does not declare one.
    UnknownPortCount {
        /// The file.
        path: PathBuf,
    },
    /// The `.sNp` file name disagrees with the given or actual port count.
    FileNamePortCount {
        /// `N` of the file name.
        name: usize,
        /// The given port count, or that of the network being written.
        ports: usize,
    },
    /// A port count of zero was given.
    NoPorts,
    /// There is no option line before the data, or none at all.
    MissingOptionLine {
        /// The first data line, if there is one.
        line: Option<usize>,
    },
    /// The option line is malformed.
    OptionLine {
        /// Line number.
        line: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// The option line lists a number of references other than 1 or `N`.
    ReferenceCount {
        /// Line number.
        line: usize,
        /// The port count.
        ports: usize,
        /// How many references are listed.
        references: usize,
    },
    /// Valid Touchstone content that this reader does not handle.
    Unsupported {
        /// Line number.
        line: usize,
        /// What it is.
        what: String,
    },
    /// A data token is not an acceptable number.
    Value {
        /// Line number.
        line: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// A data line has the wrong number of values.
    ValueCount {
        /// Line number.
        line: usize,
        /// What the line should hold.
        expected: String,
        /// How many values it holds.
        actual: usize,
    },
    /// The file ends inside a record.
    Truncated {
        /// First line of the incomplete record.
        line: usize,
    },
    /// The file has no network data.
    NoData,
    /// A frequency is not higher than the one before it.
    FrequencyOrder {
        /// Line number.
        line: usize,
    },
    /// Y or Z data have no S representation.
    Conversion {
        /// First line of the record.
        line: usize,
        /// The failed conversion.
        error: NetworkError,
    },
    /// `[Number of Ports]` disagrees with the given port count or file name.
    PortCountMismatch {
        /// Line number.
        line: usize,
        /// The count in the file.
        declared: usize,
        /// The given count.
        expected: usize,
    },
    /// `[Reference]` does not have one value per port.
    ReferenceKeywordCount {
        /// Line of the keyword.
        line: usize,
        /// The port count.
        ports: usize,
        /// How many references are listed.
        references: usize,
    },
    /// The number of records differs from `[Number of Frequencies]` or
    /// `[Number of Noise Frequencies]`.
    FrequencyCount {
        /// Line that ends the data.
        line: usize,
        /// Whether these are the noise frequencies.
        noise: bool,
        /// The count in the keyword.
        declared: usize,
        /// The number of records.
        found: usize,
    },
    /// A required 2.0 keyword is absent where it was needed.
    MissingKeyword {
        /// Line where it was needed; the last line at the end of the file.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A 2.0 keyword is repeated, out of place or not permitted in this file.
    MisplacedKeyword {
        /// Line number.
        line: usize,
        /// The keyword.
        keyword: &'static str,
        /// Why it cannot be here.
        reason: &'static str,
    },
    /// The argument of a 2.0 keyword is not acceptable.
    KeywordArgument {
        /// Line number.
        line: usize,
        /// The keyword.
        keyword: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// There is text after `[End]`.
    TextAfterEnd {
        /// Line number.
        line: usize,
    },
    /// The data cannot be expressed in the chosen version.
    Unwritable {
        /// Why not.
        reason: String,
    },
}

impl fmt::Display for TouchstoneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "{}: {message}", path.display()),
            Self::UnknownPortCount { path } => write!(
                f,
                "{}: the file name does not end in .sNp, no port count was given and the file declares none",
                path.display()
            ),
            Self::FileNamePortCount { name, ports } => write!(
                f,
                "the file name says {name} ports but the port count is {ports}"
            ),
            Self::NoPorts => write!(f, "a network needs at least one port"),
            Self::MissingOptionLine { line: Some(line) } => {
                write!(f, "line {line}: data before the option line")
            }
            Self::MissingOptionLine { line: None } => write!(f, "there is no option line"),
            Self::OptionLine { line, reason } => {
                write!(f, "line {line}: invalid option line: {reason}")
            }
            Self::ReferenceCount {
                line,
                ports,
                references,
            } => write!(
                f,
                "line {line}: R lists {references} values for a {ports}-port; give one or one per port"
            ),
            Self::Unsupported { line, what } => write!(f, "line {line}: unsupported: {what}"),
            Self::Value { line, reason } => write!(f, "line {line}: {reason}"),
            Self::ValueCount {
                line,
                expected,
                actual,
            } => write!(f, "line {line}: expected {expected}, found {actual} values"),
            Self::Truncated { line } => write!(
                f,
                "the data ends inside the record that starts at line {line}"
            ),
            Self::NoData => write!(f, "there is no network data"),
            Self::FrequencyOrder { line } => write!(
                f,
                "line {line}: frequencies must be in strictly increasing order"
            ),
            Self::Conversion { line, error } => write!(f, "line {line}: {error}"),
            Self::PortCountMismatch {
                line,
                declared,
                expected,
            } => write!(
                f,
                "line {line}: [Number of Ports] is {declared} but the port count is {expected}"
            ),
            Self::ReferenceKeywordCount {
                line,
                ports,
                references,
            } => write!(
                f,
                "line {line}: [Reference] lists {references} values for a {ports}-port; give one per port"
            ),
            Self::FrequencyCount {
                line,
                noise,
                declared,
                found,
            } => {
                let kind = if *noise { "Noise " } else { "" };
                write!(
                    f,
                    "line {line}: [Number of {kind}Frequencies] is {declared} but the data has {found}"
                )
            }
            Self::MissingKeyword { line, keyword } => {
                write!(f, "line {line}: missing {keyword}")
            }
            Self::MisplacedKeyword {
                line,
                keyword,
                reason,
            } => write!(f, "line {line}: {keyword} {reason}"),
            Self::KeywordArgument {
                line,
                keyword,
                reason,
            } => write!(f, "line {line}: {keyword}: {reason}"),
            Self::TextAfterEnd { line } => write!(f, "line {line}: text after [End]"),
            Self::Unwritable { reason } => write!(f, "cannot write as Touchstone: {reason}"),
        }
    }
}

impl std::error::Error for TouchstoneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Conversion { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// `N` from a file name ending in `.sNp` (any case), if it does.
pub fn port_count_from_path(path: &Path) -> Option<usize> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let digits = extension.strip_prefix('s')?.strip_suffix('p')?;
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok().filter(|&ports| ports > 0)
}

/// Reads a file. The port count comes from the `.sNp` file name, from `ports`
/// or from `[Number of Ports]` of a 2.0 file; those available must agree. Bytes
/// that are not UTF-8 are tolerated in comments.
pub fn read_file(
    path: impl AsRef<Path>,
    ports: Option<usize>,
) -> Result<Touchstone, TouchstoneError> {
    let path = path.as_ref();
    let ports = match (port_count_from_path(path), ports) {
        (Some(name), Some(ports)) if name != ports => {
            return Err(TouchstoneError::FileNamePortCount { name, ports })
        }
        (name, ports) => ports.or(name),
    };
    let bytes = std::fs::read(path).map_err(|error| io_error(path, error))?;
    let text = String::from_utf8_lossy(&bytes);
    match ports {
        Some(ports) => parse(&text, ports),
        None if v2::is_v2(&text) => v2::parse(&text, None),
        None => Err(TouchstoneError::UnknownPortCount {
            path: path.to_owned(),
        }),
    }
}

/// Writes a file. A `.sNp` file name must agree with the port count. Nothing is
/// written if the data cannot be expressed; see [`write_string`].
pub fn write_file(
    path: impl AsRef<Path>,
    data: &Touchstone,
    options: WriteOptions,
) -> Result<(), TouchstoneError> {
    let path = path.as_ref();
    let ports = data.network.port_count();
    if let Some(name) = port_count_from_path(path) {
        if name != ports {
            return Err(TouchstoneError::FileNamePortCount { name, ports });
        }
    }
    let text = write_string(data, options)?;
    std::fs::write(path, text).map_err(|error| io_error(path, error))
}

fn io_error(path: &Path, error: std::io::Error) -> TouchstoneError {
    TouchstoneError::Io {
        path: path.to_owned(),
        message: error.to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Parameter {
    S,
    Y,
    Z,
}

struct OptionLine {
    unit: FrequencyUnit,
    parameter: Parameter,
    format: Format,
    /// One value, or one per port.
    references: Vec<f64>,
}

/// `ports` is `None` in a 2.0 file, where `R` takes a single value.
fn parse_option_line(
    text: &str,
    line: usize,
    ports: Option<usize>,
) -> Result<OptionLine, TouchstoneError> {
    let invalid = |reason: String| TouchstoneError::OptionLine { line, reason };
    let mut unit = None;
    let mut parameter = None;
    let mut format = None;
    let mut references: Option<Vec<f64>> = None;
    let mut tokens = text.split_whitespace().peekable();
    while let Some(token) = tokens.next() {
        let repeated = match token.to_ascii_lowercase().as_str() {
            "hz" => unit.replace(FrequencyUnit::Hz).is_some(),
            "khz" => unit.replace(FrequencyUnit::KHz).is_some(),
            "mhz" => unit.replace(FrequencyUnit::MHz).is_some(),
            "ghz" => unit.replace(FrequencyUnit::GHz).is_some(),
            "s" => parameter.replace(Parameter::S).is_some(),
            "y" => parameter.replace(Parameter::Y).is_some(),
            "z" => parameter.replace(Parameter::Z).is_some(),
            "h" | "g" => {
                return Err(TouchstoneError::Unsupported {
                    line,
                    what: format!("{} (hybrid) parameters", token.to_ascii_uppercase()),
                })
            }
            "ri" => format.replace(Format::Ri).is_some(),
            "ma" => format.replace(Format::Ma).is_some(),
            "db" => format.replace(Format::Db).is_some(),
            "r" => {
                let mut values = Vec::new();
                while let Some(value) = tokens.peek().and_then(|t| t.parse::<f64>().ok()) {
                    if !value.is_finite() || value <= 0.0 {
                        return Err(invalid(format!(
                            "reference resistance must be positive and finite, found {value}"
                        )));
                    }
                    values.push(value);
                    tokens.next();
                }
                if values.is_empty() {
                    return Err(invalid("R is not followed by a number".into()));
                }
                if values.len() != 1 {
                    let Some(ports) = ports else {
                        return Err(invalid("version 2.0 takes a single R value".into()));
                    };
                    if values.len() != ports {
                        return Err(TouchstoneError::ReferenceCount {
                            line,
                            ports,
                            references: values.len(),
                        });
                    }
                    if tokens.peek().is_some() {
                        return Err(invalid("per-port R values must end the line".into()));
                    }
                }
                references.replace(values).is_some()
            }
            _ => return Err(invalid(format!("unknown parameter {token:?}"))),
        };
        if repeated {
            return Err(invalid(format!("{token:?} repeats an earlier parameter")));
        }
    }
    Ok(OptionLine {
        unit: unit.unwrap_or(FrequencyUnit::GHz),
        parameter: parameter.unwrap_or(Parameter::S),
        format: format.unwrap_or(Format::Ma),
        references: references.unwrap_or_else(|| vec![50.0]),
    })
}

fn polar(magnitude: f64, degrees: f64) -> Complex<f64> {
    // Preserve the exact zeros on each axis. Even a tiny spurious component
    // can turn a singular Y or Z conversion into a finite result.
    match degrees % 360.0 {
        0.0 => Complex::new(magnitude, 0.0),
        90.0 | -270.0 => Complex::new(0.0, magnitude),
        180.0 | -180.0 => Complex::new(-magnitude, 0.0),
        270.0 | -90.0 => Complex::new(0.0, -magnitude),
        angle => Complex::from_polar(magnitude, angle.to_radians()),
    }
}

fn entry(
    format: Format,
    first: f64,
    second: f64,
    line: usize,
) -> Result<Complex<f64>, TouchstoneError> {
    let value = match format {
        Format::Ri => Complex::new(first, second),
        Format::Ma if first < 0.0 => {
            return Err(TouchstoneError::Value {
                line,
                reason: format!("negative magnitude {first}"),
            })
        }
        Format::Ma => polar(first, second),
        Format::Db => polar(10f64.powf(first / 20.0), second),
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TouchstoneError::Value {
            line,
            reason: format!("{first} dB is outside the finite range"),
        })
    }
}

fn hertz(line: usize, value: f64, unit: FrequencyUnit) -> Result<f64, TouchstoneError> {
    let hertz = value * unit.hertz();
    if value >= 0.0 && hertz.is_finite() {
        Ok(hertz)
    } else {
        Err(TouchstoneError::Value {
            line,
            reason: format!("frequency {value} is negative or out of range"),
        })
    }
}

/// One line of noise data, with `gamma_opt` and `rn_ohms` as written.
fn noise_point(
    line: usize,
    values: &[f64],
    unit: FrequencyUnit,
    previous: Option<&NoisePoint>,
) -> Result<NoisePoint, TouchstoneError> {
    let &[frequency, nf_min_db, magnitude, degrees, rn_ohms] = values else {
        return Err(TouchstoneError::ValueCount {
            line,
            expected: "five noise parameter values".into(),
            actual: values.len(),
        });
    };
    let frequency_hz = hertz(line, frequency, unit)?;
    if previous.is_some_and(|point| frequency_hz <= point.frequency_hz) {
        return Err(TouchstoneError::FrequencyOrder { line });
    }
    Ok(NoisePoint {
        frequency_hz,
        nf_min_db,
        gamma_opt: entry(Format::Ma, magnitude, degrees, line)?,
        rn_ohms,
    })
}

/// The lines that hold more than a comment, numbered from 1.
fn content_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    // Splitting on both terminators makes CR+LF two breaks, so split on LF
    // first and number the CR-only breaks within it.
    text.split('\n')
        .flat_map(|line| line.strip_suffix('\r').unwrap_or(line).split('\r'))
        .enumerate()
        .filter_map(|(index, raw)| {
            let content = raw.split_once('!').map_or(raw, |(data, _)| data).trim();
            (!content.is_empty()).then_some((index + 1, content))
        })
}

/// Replaces `values` with the numbers of a data line.
fn parse_values(line: usize, content: &str, values: &mut Vec<f64>) -> Result<(), TouchstoneError> {
    values.clear();
    for token in content.split_whitespace() {
        match token.parse::<f64>() {
            Ok(value) if value.is_finite() => values.push(value),
            _ => {
                return Err(TouchstoneError::Value {
                    line,
                    reason: format!("{token:?} is not a finite number"),
                })
            }
        }
    }
    Ok(())
}

/// State of the data section.
struct Reader {
    ports: usize,
    options: OptionLine,
    /// Frequencies in hertz of the complete records.
    frequencies: Vec<f64>,
    matrices: Vec<ComplexMatrix>,
    /// The record being read: first line, frequency and entries so far.
    pending: Option<(usize, f64, Vec<Complex<f64>>)>,
    noise: Vec<NoisePoint>,
}

impl Reader {
    fn data_line(&mut self, line: usize, values: &[f64]) -> Result<(), TouchstoneError> {
        if !self.noise.is_empty() {
            return self.noise_line(line, values);
        }
        // The noise section starts at a five-value line that does not continue
        // the frequency sweep.
        if self.pending.is_none() && values.len() == 5 {
            if let Some(&highest) = self.frequencies.last() {
                if values[0] * self.options.unit.hertz() <= highest {
                    if self.ports != 2 {
                        return Err(TouchstoneError::Unsupported {
                            line,
                            what:
                                "a five-value line that restarts the frequency sweep: noise data \
                                   is only defined for two-ports"
                                    .into(),
                        });
                    }
                    return self.noise_line(line, values);
                }
            }
        }
        let starts_record = self.pending.is_none();
        let data = &values[usize::from(starts_record)..];
        self.check_count(line, data.len(), values.len())?;
        let entries = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[first, second]| entry(self.options.format, first, second, line))
            .collect::<Result<Vec<_>, _>>()?;
        if starts_record {
            let frequency = hertz(line, values[0], self.options.unit)?;
            if self.frequencies.last().is_some_and(|&f| frequency <= f) {
                return Err(TouchstoneError::FrequencyOrder { line });
            }
            self.pending = Some((line, frequency, entries));
        } else if let Some((_, _, pending)) = &mut self.pending {
            pending.extend(entries);
        }
        self.finish_record()
    }

    /// `data` counts the values of the line without the frequency.
    fn check_count(&self, line: usize, data: usize, actual: usize) -> Result<(), TouchstoneError> {
        let ports = self.ports;
        let expected = if ports <= 2 {
            let pairs = ports * ports;
            (data != 2 * pairs).then(|| format!("a frequency and {} values on one line", 2 * pairs))
        } else {
            let filled = self.pending.as_ref().map_or(0, |(_, _, p)| p.len());
            let most = PAIRS_PER_LINE.min(ports - filled % ports);
            (data == 0 || !data.is_multiple_of(2) || data / 2 > most).then(|| {
                let start = if self.pending.is_none() {
                    "a frequency and "
                } else {
                    ""
                };
                format!("{start}1 to {most} value pairs (rest of the matrix row)")
            })
        };
        match expected {
            Some(expected) => Err(TouchstoneError::ValueCount {
                line,
                expected,
                actual,
            }),
            None => Ok(()),
        }
    }

    fn finish_record(&mut self) -> Result<(), TouchstoneError> {
        let ports = self.ports;
        // Dividing avoids overflow for an absurd port count.
        let complete = self
            .pending
            .as_ref()
            .is_some_and(|(_, _, p)| p.len() % ports == 0 && p.len() / ports == ports);
        if !complete {
            return Ok(());
        }
        let Some((line, frequency, entries)) = self.pending.take() else {
            return Ok(());
        };
        // The two-port order N11 N21 N12 N22 is column-major.
        let matrix = if ports == 2 {
            ComplexMatrix::from_column_slice(ports, ports, &entries)
        } else {
            ComplexMatrix::from_row_slice(ports, ports, &entries)
        };
        let matrix = match self.options.parameter {
            Parameter::S => Ok(matrix),
            Parameter::Y => y_to_s(&matrix, &vec![1.0; ports]),
            Parameter::Z => z_to_s(&matrix, &vec![1.0; ports]),
        }
        .map_err(|error| TouchstoneError::Conversion { line, error })?;
        self.frequencies.push(frequency);
        self.matrices.push(matrix);
        Ok(())
    }

    fn noise_line(&mut self, line: usize, values: &[f64]) -> Result<(), TouchstoneError> {
        let mut point = noise_point(line, values, self.options.unit, self.noise.last())?;
        // 1.x normalizes the noise resistance to the reference resistance.
        let rn = point.rn_ohms;
        point.rn_ohms = rn * self.options.references[0];
        if !point.rn_ohms.is_finite() {
            return Err(TouchstoneError::Value {
                line,
                reason: format!("noise resistance {rn} is out of range"),
            });
        }
        self.noise.push(point);
        Ok(())
    }

    fn finish(self) -> Result<Touchstone, TouchstoneError> {
        if let Some((line, _, _)) = self.pending {
            return Err(TouchstoneError::Truncated { line });
        }
        if self.matrices.is_empty() {
            return Err(TouchstoneError::NoData);
        }
        // A complete record holds N² entries, so N is small enough to allocate.
        let references = match self.options.references[..] {
            [reference] => vec![reference; self.ports],
            _ => self.options.references,
        };
        // The reader has established every invariant of `Network`.
        let network = Network::new(self.frequencies, references, self.matrices)
            .map_err(|error| TouchstoneError::Conversion { line: 1, error })?;
        Ok(Touchstone {
            network,
            noise: self.noise,
        })
    }
}

/// Parses the text of a `ports`-port Touchstone file. A 2.0 file must declare
/// that number of ports.
///
/// # Examples
///
/// ```
/// use sparam::touchstone::parse;
///
/// let file = parse("# MHz S RI R 75\n100 0.5 -0.25 ! one port\n", 1).unwrap();
/// assert_eq!(file.network.frequencies(), [1.0e8]);
/// assert_eq!(file.network.reference_impedances(), [75.0]);
/// assert_eq!(file.network.matrices()[0][(0, 0)].im, -0.25);
/// ```
pub fn parse(text: &str, ports: usize) -> Result<Touchstone, TouchstoneError> {
    if ports == 0 {
        return Err(TouchstoneError::NoPorts);
    }
    if v2::is_v2(text) {
        return v2::parse(text, Some(ports));
    }
    let mut reader: Option<Reader> = None;
    let mut values = Vec::new();
    for (line, content) in content_lines(text) {
        if content.starts_with('[') {
            let keyword = content.split_inclusive(']').next().unwrap_or(content);
            return Err(TouchstoneError::Unsupported {
                line,
                what: format!("Touchstone 2.x keyword {keyword} in a 1.x file"),
            });
        }
        if let Some(options) = content.strip_prefix('#') {
            if reader.is_none() {
                let options = parse_option_line(options, line, Some(ports))?;
                // Y and Z data need one reference for all ports.
                let first = options.references[0];
                if options.parameter != Parameter::S
                    && options.references.iter().any(|&r| r != first)
                {
                    return Err(TouchstoneError::Unsupported {
                        line,
                        what: "Y or Z data with unequal per-port references".into(),
                    });
                }
                reader = Some(Reader {
                    ports,
                    options,
                    frequencies: Vec::new(),
                    matrices: Vec::new(),
                    pending: None,
                    noise: Vec::new(),
                });
            }
            continue;
        }
        let Some(reader) = &mut reader else {
            return Err(TouchstoneError::MissingOptionLine { line: Some(line) });
        };
        parse_values(line, content, &mut values)?;
        reader.data_line(line, &values)?;
    }
    reader
        .ok_or(TouchstoneError::MissingOptionLine { line: None })?
        .finish()
}

/// Parses the text of a Touchstone 2.0 file, taking the port count from
/// `[Number of Ports]`. A 1.x file declares none and needs [`parse`].
///
/// # Examples
///
/// ```
/// use sparam::touchstone::parse_declared;
///
/// let file = parse_declared(
///     "[Version] 2.0\n# Hz S RI\n[Number of Ports] 1\n\
///      [Number of Frequencies] 1\n[Reference] 75\n[Network Data]\n1 0.5 0\n[End]\n",
/// )
/// .unwrap();
/// assert_eq!(file.network.reference_impedances(), [75.0]);
/// ```
pub fn parse_declared(text: &str) -> Result<Touchstone, TouchstoneError> {
    v2::parse(text, None)
}

fn unwritable(reason: impl Into<String>) -> TouchstoneError {
    TouchstoneError::Unwritable {
        reason: reason.into(),
    }
}

/// Converts frequencies to the file unit, checking that reading them back gives
/// the same, strictly increasing sweep.
fn file_frequencies(
    hertz: impl Iterator<Item = f64>,
    unit: FrequencyUnit,
    what: &str,
) -> Result<Vec<f64>, TouchstoneError> {
    let mut previous = None;
    hertz
        .map(|frequency| {
            let value = frequency / unit.hertz();
            let back = value * unit.hertz();
            if !(frequency >= 0.0 && frequency.is_finite() && back.is_finite()) {
                return Err(unwritable(format!("invalid {what} frequency {frequency}")));
            }
            if (back - frequency).abs() > 1e-12 * frequency {
                return Err(unwritable(format!(
                    "{what} frequency {frequency} Hz loses precision in {}",
                    unit.name()
                )));
            }
            if previous.is_some_and(|p| back <= p) {
                return Err(unwritable(format!(
                    "{what} frequencies are not strictly increasing"
                )));
            }
            previous = Some(back);
            Ok(value)
        })
        .collect()
}

fn pair(format: Format, value: Complex<f64>) -> Result<(f64, f64), TouchstoneError> {
    let degrees = || value.im.atan2(value.re) * (180.0 / PI);
    let (first, second) = match format {
        Format::Ri => (value.re, value.im),
        Format::Ma => (value.norm(), degrees()),
        Format::Db if value.norm() == 0.0 => (ZERO_DB, 0.0),
        Format::Db => {
            let db = 20.0 * value.norm().log10();
            // The nearest dB encoding of MAX can round above the range of
            // 10^(dB/20). The adjacent lower encoding decodes to a finite value.
            let db = if db == 20.0 * f64::MAX.log10() {
                db.next_down()
            } else {
                db
            };
            (db, degrees())
        }
    };
    if first.is_finite() && second.is_finite() {
        Ok((first, second))
    } else {
        Err(unwritable(format!(
            "the magnitude of {value} is out of range"
        )))
    }
}

/// Formats S data as a file of the chosen version. Equal references are written
/// as a single `R`; unequal ones as `R n1 … np` in 1.x and as `[Reference]` in
/// 2.0. Numbers carry enough digits to read back exactly.
///
/// Fails if frequencies are not strictly increasing, or if noise data belongs
/// to a network that is not a two-port, starts above the highest network
/// frequency or is not finite.
pub fn write_string(data: &Touchstone, options: WriteOptions) -> Result<String, TouchstoneError> {
    let network = &data.network;
    let ports = network.port_count();
    let references = network.reference_impedances();
    let WriteOptions {
        format,
        unit,
        version,
    } = options;
    let network_hz = network.frequencies();
    if let Some(first) = data.noise.first() {
        if ports != 2 {
            return Err(unwritable("noise data is only defined for two-ports"));
        }
        if network_hz
            .last()
            .is_some_and(|&highest| first.frequency_hz > highest)
        {
            return Err(unwritable(
                "noise data starts above the highest network frequency",
            ));
        }
    }
    let frequencies = file_frequencies(network_hz.iter().copied(), unit, "network")?;
    let noise_frequencies = file_frequencies(
        data.noise.iter().map(|point| point.frequency_hz),
        unit,
        "noise",
    )?;

    // `{:?}` of an f64 is the shortest text that reads back to the same value,
    // with an exponent where that is shorter. Writing to a String cannot fail.
    let format_name = match format {
        Format::Ri => "RI",
        Format::Ma => "MA",
        Format::Db => "DB",
    };
    let option_line = format!("# {} S {format_name} R", unit.name());
    let uniform = references.iter().all(|&r| r == references[0]);
    let listed = &references[..if uniform { 1 } else { ports }];
    let mut text = String::new();
    match version {
        Version::V1 => {
            text.push_str(&option_line);
            for reference in listed {
                let _ = write!(text, " {reference:?}");
            }
            text.push('\n');
        }
        Version::V2 => {
            // `R` is the port 1 reference, so that the noise reflection
            // coefficient needs no conversion.
            let _ = writeln!(
                text,
                "[Version] 2.0\n{option_line} {:?}\n[Number of Ports] {ports}",
                references[0]
            );
            if ports == 2 {
                text.push_str("[Two-Port Data Order] 21_12\n");
            }
            let _ = writeln!(text, "[Number of Frequencies] {}", frequencies.len());
            if !data.noise.is_empty() {
                let _ = writeln!(text, "[Number of Noise Frequencies] {}", data.noise.len());
            }
            if !uniform {
                text.push_str("[Reference]");
                for reference in listed {
                    let _ = write!(text, " {reference:?}");
                }
                text.push('\n');
            }
            text.push_str("[Network Data]\n");
        }
    }

    for (&frequency, matrix) in frequencies.iter().zip(network.matrices()) {
        let _ = write!(text, "{frequency:?}");
        if ports <= 2 {
            // Column-major storage is the order N11 N21 N12 N22.
            for &value in matrix.iter() {
                let (first, second) = pair(format, value)?;
                let _ = write!(text, " {first:?} {second:?}");
            }
            text.push('\n');
        } else {
            for row in 0..ports {
                for column in 0..ports {
                    if column % PAIRS_PER_LINE == 0 && (row, column) != (0, 0) {
                        text.push('\n');
                    }
                    let (first, second) = pair(format, matrix[(row, column)])?;
                    let _ = write!(text, " {first:?} {second:?}");
                }
            }
            text.push('\n');
        }
    }

    if version == Version::V2 && !data.noise.is_empty() {
        text.push_str("[Noise Data]\n");
    }
    for (&frequency, point) in noise_frequencies.iter().zip(&data.noise) {
        let (magnitude, degrees) = pair(Format::Ma, point.gamma_opt)?;
        let rn = match version {
            Version::V1 => point.rn_ohms / references[0],
            Version::V2 => point.rn_ohms,
        };
        if !(point.nf_min_db.is_finite() && rn.is_finite()) {
            return Err(unwritable("noise data is not finite"));
        }
        let _ = writeln!(
            text,
            "{frequency:?} {:?} {magnitude:?} {degrees:?} {rn:?}",
            point.nf_min_db
        );
    }
    if version == Version::V2 {
        text.push_str("[End]\n");
    }
    Ok(text)
}
