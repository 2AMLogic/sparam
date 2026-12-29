//! The Touchstone 2.0 reader. The parent module documents the format and cites
//! the specification.

use crate::network::{y_to_s, z_to_s, Complex, ComplexMatrix, Network};

use super::{
    content_lines, entry, hertz, noise_point, parse_option_line, parse_values, NoisePoint,
    OptionLine, Parameter, Touchstone, TouchstoneError,
};

const VERSION: &str = "[Version]";
const PORTS: &str = "[Number of Ports]";
const ORDER: &str = "[Two-Port Data Order]";
const FREQUENCIES: &str = "[Number of Frequencies]";
const NOISE_FREQUENCIES: &str = "[Number of Noise Frequencies]";
const REFERENCE: &str = "[Reference]";
const MATRIX_FORMAT: &str = "[Matrix Format]";
const BEGIN_INFORMATION: &str = "[Begin Information]";
const END_INFORMATION: &str = "[End Information]";
const NETWORK_DATA: &str = "[Network Data]";
const NOISE_DATA: &str = "[Noise Data]";
const END: &str = "[End]";

/// Every keyword this reader accepts.
const KEYWORDS: [&str; 12] = [
    VERSION,
    PORTS,
    ORDER,
    FREQUENCIES,
    NOISE_FREQUENCIES,
    REFERENCE,
    MATRIX_FORMAT,
    BEGIN_INFORMATION,
    END_INFORMATION,
    NETWORK_DATA,
    NOISE_DATA,
    END,
];

/// The bracketed part of a keyword line and its argument.
fn split(content: &str) -> (&str, &str) {
    let end = content.find(']').map_or(content.len(), |at| at + 1);
    let (keyword, argument) = content.split_at(end);
    (keyword, argument.trim())
}

/// The accepted keyword that `text` spells, ignoring case and taking a dash
/// for a space.
fn known(text: &str) -> Option<&'static str> {
    let fold = |s: &str| s.to_ascii_lowercase().replace('-', " ");
    let text = fold(text);
    KEYWORDS.into_iter().find(|keyword| fold(keyword) == text)
}

pub(super) fn is_v2(text: &str) -> bool {
    content_lines(text)
        .next()
        .is_some_and(|(_, content)| known(split(content).0) == Some(VERSION))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Section {
    /// Before `[Network Data]`.
    Header,
    /// The arguments of the `[Reference]` on this line.
    Reference(usize),
    Information,
    Network,
    Noise,
    Ended,
}

/// Order of the two off-diagonal entries of a 2-port record.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Order {
    RowMajor,
    ColumnMajor,
}

struct Reader {
    ports: usize,
    options: OptionLine,
    section: Section,
    order: Option<Order>,
    declared: Option<usize>,
    declared_noise: Option<usize>,
    references: Option<Vec<f64>>,
    matrix_format: bool,
    information: bool,
    frequencies: Vec<f64>,
    matrices: Vec<ComplexMatrix>,
    /// The record being read: first line, frequency and entries so far.
    pending: Option<(usize, f64, Vec<Complex<f64>>)>,
    /// The first value of a pair split over two lines.
    half: Option<f64>,
    noise: Vec<NoisePoint>,
}

fn count(line: usize, keyword: &'static str, argument: &str) -> Result<usize, TouchstoneError> {
    argument
        .parse()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| TouchstoneError::KeywordArgument {
            line,
            keyword,
            reason: format!("expected a positive integer, found {argument:?}"),
        })
}

fn no_argument(line: usize, keyword: &'static str, argument: &str) -> Result<(), TouchstoneError> {
    if argument.is_empty() {
        Ok(())
    } else {
        Err(TouchstoneError::KeywordArgument {
            line,
            keyword,
            reason: format!("takes no argument, found {argument:?}"),
        })
    }
}

fn once<T>(
    slot: &mut Option<T>,
    value: T,
    line: usize,
    keyword: &'static str,
) -> Result<(), TouchstoneError> {
    match slot.replace(value) {
        None => Ok(()),
        Some(_) => Err(repeated(line, keyword)),
    }
}

fn repeated(line: usize, keyword: &'static str) -> TouchstoneError {
    TouchstoneError::MisplacedKeyword {
        line,
        keyword,
        reason: "appears more than once",
    }
}

impl Reader {
    fn keyword(
        &mut self,
        line: usize,
        keyword: &'static str,
        argument: &str,
    ) -> Result<(), TouchstoneError> {
        let misplaced = |reason| TouchstoneError::MisplacedKeyword {
            line,
            keyword,
            reason,
        };
        match keyword {
            VERSION | PORTS => return Err(repeated(line, keyword)),
            END_INFORMATION => return Err(misplaced("has no [Begin Information] before it")),
            NOISE_DATA => {
                if self.section != Section::Network {
                    return Err(misplaced("must follow the network data"));
                }
                no_argument(line, keyword, argument)?;
                self.end_network(line)?;
                if self.declared_noise.is_none() {
                    return Err(TouchstoneError::MissingKeyword {
                        line,
                        keyword: NOISE_FREQUENCIES,
                    });
                }
                self.section = Section::Noise;
            }
            END => {
                no_argument(line, keyword, argument)?;
                match self.section {
                    Section::Network => {
                        self.end_network(line)?;
                        if self.declared_noise.is_some() {
                            return Err(TouchstoneError::MissingKeyword {
                                line,
                                keyword: NOISE_DATA,
                            });
                        }
                    }
                    Section::Noise => self.end_noise(line)?,
                    _ => {
                        return Err(TouchstoneError::MissingKeyword {
                            line,
                            keyword: NETWORK_DATA,
                        })
                    }
                }
                self.section = Section::Ended;
            }
            _ => {
                if self.section != Section::Header {
                    return Err(misplaced("must come before [Network Data]"));
                }
                self.header_keyword(line, keyword, argument)?;
            }
        }
        Ok(())
    }

    fn header_keyword(
        &mut self,
        line: usize,
        keyword: &'static str,
        argument: &str,
    ) -> Result<(), TouchstoneError> {
        let invalid = |reason: String| TouchstoneError::KeywordArgument {
            line,
            keyword,
            reason,
        };
        match keyword {
            ORDER => {
                if self.ports != 2 {
                    return Err(TouchstoneError::MisplacedKeyword {
                        line,
                        keyword,
                        reason: "is only permitted for two ports",
                    });
                }
                let order = match argument {
                    "12_21" => Order::RowMajor,
                    "21_12" => Order::ColumnMajor,
                    _ => {
                        return Err(invalid(format!(
                            "expected 12_21 or 21_12, found {argument:?}"
                        )))
                    }
                };
                once(&mut self.order, order, line, keyword)?;
            }
            FREQUENCIES => {
                let n = count(line, keyword, argument)?;
                once(&mut self.declared, n, line, keyword)?;
            }
            NOISE_FREQUENCIES => {
                if self.ports != 2 {
                    return Err(TouchstoneError::MisplacedKeyword {
                        line,
                        keyword,
                        reason: "is only permitted for two ports",
                    });
                }
                let n = count(line, keyword, argument)?;
                once(&mut self.declared_noise, n, line, keyword)?;
            }
            REFERENCE => {
                once(&mut self.references, Vec::new(), line, keyword)?;
                self.section = Section::Reference(line);
                self.reference_values(line, argument)?;
            }
            MATRIX_FORMAT => {
                if std::mem::replace(&mut self.matrix_format, true) {
                    return Err(repeated(line, keyword));
                }
                match argument.to_ascii_lowercase().as_str() {
                    "full" => {}
                    "lower" | "upper" => {
                        return Err(TouchstoneError::Unsupported {
                            line,
                            what: format!("{keyword} {argument}"),
                        })
                    }
                    _ => {
                        return Err(invalid(format!(
                            "expected Full, Lower or Upper, found {argument:?}"
                        )))
                    }
                }
            }
            BEGIN_INFORMATION => {
                if std::mem::replace(&mut self.information, true) {
                    return Err(repeated(line, keyword));
                }
                self.section = Section::Information;
            }
            NETWORK_DATA => {
                no_argument(line, keyword, argument)?;
                if self.declared.is_none() {
                    return Err(TouchstoneError::MissingKeyword {
                        line,
                        keyword: FREQUENCIES,
                    });
                }
                if self.ports == 2 && self.order.is_none() {
                    return Err(TouchstoneError::MissingKeyword {
                        line,
                        keyword: ORDER,
                    });
                }
                self.section = Section::Network;
            }
            _ => unreachable!("{keyword} is handled by the caller"),
        }
        Ok(())
    }

    fn reference_values(&mut self, line: usize, text: &str) -> Result<(), TouchstoneError> {
        let references = self.references.get_or_insert_default();
        for token in text.split_whitespace() {
            match token.parse::<f64>() {
                Ok(value) if value.is_finite() && value > 0.0 => references.push(value),
                _ => {
                    return Err(TouchstoneError::KeywordArgument {
                        line,
                        keyword: REFERENCE,
                        reason: format!("{token:?} is not a positive, finite resistance"),
                    })
                }
            }
        }
        Ok(())
    }

    /// Checks the `[Reference]` count once its arguments are over.
    fn end_reference(&mut self) -> Result<(), TouchstoneError> {
        let Section::Reference(line) = self.section else {
            return Ok(());
        };
        self.section = Section::Header;
        let references = self.references.as_ref().map_or(0, Vec::len);
        if references == self.ports {
            Ok(())
        } else {
            Err(TouchstoneError::ReferenceKeywordCount {
                line,
                ports: self.ports,
                references,
            })
        }
    }

    fn network_line(&mut self, line: usize, values: &[f64]) -> Result<(), TouchstoneError> {
        let mut values = values.iter().copied();
        if self.pending.is_none() {
            let Some(first) = values.next() else {
                return Ok(());
            };
            let frequency = hertz(line, first, self.options.unit)?;
            if self.frequencies.last().is_some_and(|&f| frequency <= f) {
                return Err(TouchstoneError::FrequencyOrder { line });
            }
            self.pending = Some((line, frequency, Vec::new()));
        }
        let ports = self.ports;
        while let Some(value) = values.next() {
            let Some(first) = self.half.take() else {
                self.half = Some(value);
                continue;
            };
            let value = entry(self.options.format, first, value, line)?;
            let Some((_, _, entries)) = &mut self.pending else {
                break;
            };
            entries.push(value);
            // Dividing avoids overflow for an absurd port count.
            if entries.len() % ports == 0 && entries.len() / ports == ports {
                if values.next().is_some() {
                    return Err(TouchstoneError::Value {
                        line,
                        reason: "each frequency must start on a new line".into(),
                    });
                }
                self.finish_record()?;
            }
        }
        Ok(())
    }

    fn finish_record(&mut self) -> Result<(), TouchstoneError> {
        let Some((line, frequency, entries)) = self.pending.take() else {
            return Ok(());
        };
        let ports = self.ports;
        let matrix = if self.order == Some(Order::ColumnMajor) {
            ComplexMatrix::from_column_slice(ports, ports, &entries)
        } else {
            ComplexMatrix::from_row_slice(ports, ports, &entries)
        };
        // Y and Z data are physical values.
        let matrix = match self.options.parameter {
            Parameter::S => Ok(matrix),
            Parameter::Y => y_to_s(&matrix, &self.port_references()),
            Parameter::Z => z_to_s(&matrix, &self.port_references()),
        }
        .map_err(|error| TouchstoneError::Conversion { line, error })?;
        self.frequencies.push(frequency);
        self.matrices.push(matrix);
        Ok(())
    }

    /// One reference per port. Called only once a record has been read, so the
    /// port count is small enough to allocate.
    fn port_references(&self) -> Vec<f64> {
        match &self.references {
            Some(references) => references.clone(),
            None => vec![self.options.references[0]; self.ports],
        }
    }

    fn end_network(&self, line: usize) -> Result<(), TouchstoneError> {
        if let Some((start, _, _)) = self.pending {
            return Err(TouchstoneError::Truncated { line: start });
        }
        let declared = self.declared.unwrap_or(0);
        if self.matrices.len() == declared {
            Ok(())
        } else {
            Err(TouchstoneError::FrequencyCount {
                line,
                noise: false,
                declared,
                found: self.matrices.len(),
            })
        }
    }

    fn noise_line(&mut self, line: usize, values: &[f64]) -> Result<(), TouchstoneError> {
        let mut point = noise_point(line, values, self.options.unit, self.noise.last())?;
        let highest = self.frequencies.last().copied().unwrap_or(0.0);
        if self.noise.is_empty() && point.frequency_hz > highest {
            return Err(TouchstoneError::Value {
                line,
                reason: "noise data starts above the highest network frequency".into(),
            });
        }
        // The file's reflection coefficient is relative to the option-line R;
        // `NoisePoint` wants the port 1 reference.
        let file = self.options.references[0];
        let port = self.references.as_ref().map_or(file, |r| r[0]);
        if port != file {
            // ρ = (port − file)/(port + file), written to avoid overflow.
            let ratio = file / port;
            let rho = (1.0 - ratio) / (1.0 + ratio);
            let gamma = point.gamma_opt;
            point.gamma_opt = (gamma - rho) / (Complex::new(1.0, 0.0) - gamma * rho);
            if !point.gamma_opt.is_finite() {
                return Err(TouchstoneError::Value {
                    line,
                    reason: "the noise reflection coefficient has no value at the port 1 reference"
                        .into(),
                });
            }
        }
        self.noise.push(point);
        Ok(())
    }

    fn end_noise(&self, line: usize) -> Result<(), TouchstoneError> {
        let declared = self.declared_noise.unwrap_or(0);
        if self.noise.len() == declared {
            Ok(())
        } else {
            Err(TouchstoneError::FrequencyCount {
                line,
                noise: true,
                declared,
                found: self.noise.len(),
            })
        }
    }
}

/// Parses a 2.0 file. `expected` is the port count the caller knows, if any.
pub(super) fn parse(text: &str, expected: Option<usize>) -> Result<Touchstone, TouchstoneError> {
    let mut lines = content_lines(text).peekable();
    let mut last = 1;

    let Some((line, content)) = lines.next() else {
        return Err(TouchstoneError::MissingKeyword {
            line: last,
            keyword: VERSION,
        });
    };
    let (keyword, argument) = split(content);
    if known(keyword) != Some(VERSION) {
        return Err(TouchstoneError::MissingKeyword {
            line,
            keyword: VERSION,
        });
    }
    if argument != "2.0" {
        return Err(TouchstoneError::Unsupported {
            line,
            what: format!("{VERSION} {argument:?}"),
        });
    }

    let options = match lines.next() {
        Some((line, content)) => match content.strip_prefix('#') {
            Some(options) => {
                last = line;
                parse_option_line(options, line, None)?
            }
            None => return Err(TouchstoneError::MissingOptionLine { line: Some(line) }),
        },
        None => return Err(TouchstoneError::MissingOptionLine { line: None }),
    };
    // Later option lines are ignored.
    while lines.next_if(|(_, c)| c.starts_with('#')).is_some() {}

    let (line, content) = lines.next().unwrap_or((last, ""));
    let (keyword, argument) = split(content);
    if known(keyword) != Some(PORTS) {
        return Err(TouchstoneError::MissingKeyword {
            line,
            keyword: PORTS,
        });
    }
    let ports = count(line, PORTS, argument)?;
    if let Some(expected) = expected.filter(|&n| n != ports) {
        return Err(TouchstoneError::PortCountMismatch {
            line,
            declared: ports,
            expected,
        });
    }
    last = line;

    let mut reader = Reader {
        ports,
        options,
        section: Section::Header,
        order: None,
        declared: None,
        declared_noise: None,
        references: None,
        matrix_format: false,
        information: false,
        frequencies: Vec::new(),
        matrices: Vec::new(),
        pending: None,
        half: None,
        noise: Vec::new(),
    };
    let mut values = Vec::new();
    for (line, content) in lines {
        last = line;
        if reader.section == Section::Ended {
            return Err(TouchstoneError::TextAfterEnd { line });
        }
        if reader.section == Section::Information {
            match known(split(content).0) {
                Some(END_INFORMATION) => reader.section = Section::Header,
                Some(NETWORK_DATA | END) => {
                    return Err(TouchstoneError::MissingKeyword {
                        line,
                        keyword: END_INFORMATION,
                    })
                }
                _ => {}
            }
            continue;
        }
        if content.starts_with('#') {
            continue;
        }
        if content.starts_with('[') {
            let (text, argument) = split(content);
            let Some(keyword) = known(text) else {
                return Err(TouchstoneError::Unsupported {
                    line,
                    what: format!("keyword {text}"),
                });
            };
            reader.end_reference()?;
            reader.keyword(line, keyword, argument)?;
            continue;
        }
        match reader.section {
            Section::Reference(_) => reader.reference_values(line, content)?,
            Section::Network => {
                parse_values(line, content, &mut values)?;
                reader.network_line(line, &values)?;
            }
            Section::Noise => {
                parse_values(line, content, &mut values)?;
                reader.noise_line(line, &values)?;
            }
            _ => {
                return Err(TouchstoneError::MissingKeyword {
                    line,
                    keyword: NETWORK_DATA,
                })
            }
        }
    }
    reader.end_reference()?;
    if reader.section != Section::Ended {
        let keyword = match reader.section {
            Section::Information => END_INFORMATION,
            Section::Network | Section::Noise => END,
            _ => NETWORK_DATA,
        };
        return Err(TouchstoneError::MissingKeyword {
            line: last,
            keyword,
        });
    }
    let references = reader.port_references();
    // The reader has established every invariant of `Network`.
    let network = Network::new(reader.frequencies, references, reader.matrices)
        .map_err(|error| TouchstoneError::Conversion { line: 1, error })?;
    Ok(Touchstone {
        network,
        noise: reader.noise,
    })
}
