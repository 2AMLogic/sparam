//! `sparam time`: phase, group delay, impulse and step response of one S
//! entry, and optionally the TDR impedance profile of one port, as JSON.
//!
//! [`sparam::time_domain`] defines every quantity. This module adds only the
//! option parsing, the bounds and the two rules below.
//!
//! # Grids without a time response
//!
//! Phase and group delay need only increasing frequencies. The responses also
//! need a uniform grid from DC, or `--dc extrapolate` and a gap below it of a
//! whole number of steps. On any other grid the phase and group delay are
//! still reported, `time_response` is null and `time_unavailable` says why.
//! With `--tdr`, which cannot be answered then, the command fails instead.
//!
//! # Which time samples are kept
//!
//! The time axis runs from negative to positive, so its first samples are the
//! ones before `t = 0`. A cut list starts at `t = 0` instead, and reaches back
//! before it only if every later sample fits too. `first_sample`, counted from
//! 0 over the whole response, `first_time_s` and `last_time_s` state the slice.

use std::ffi::OsString;
use std::path::PathBuf;

use serde_json::{json, Value};
use sparam::network::Network;
use sparam::time_domain::{
    DcHandling, TimeDomainError, TimeOptions, TimeResponse, Window, MAX_KAISER_BETA,
};
use sparam::touchstone::read_file;

use super::{number, report_list, DEFAULT_MAX_POINTS};

const SCHEMA_VERSION: u32 = 1;

pub struct Options {
    file: PathBuf,
    /// 1-based (response, excitation) ports; `None` takes the default.
    entry: Option<(usize, usize)>,
    /// 1-based port.
    tdr: Option<usize>,
    time: TimeOptions,
    /// The names of `time.window` and `time.dc`, and the Kaiser `β`.
    window: &'static str,
    kaiser_beta: Option<f64>,
    dc: &'static str,
    max_points: usize,
}

/// A port number, which starts at 1.
fn port(text: &str) -> Result<usize, String> {
    text.parse()
        .ok()
        .filter(|&port| port > 0)
        .ok_or_else(|| format!("`{text}` is not a port number; ports are numbered from 1"))
}

pub fn parse(arguments: &[OsString]) -> Result<Options, String> {
    let mut options = Options {
        file: PathBuf::new(),
        entry: None,
        tdr: None,
        time: TimeOptions::default(),
        window: "hamming",
        kaiser_beta: None,
        dc: "require",
        max_points: DEFAULT_MAX_POINTS,
    };
    let mut file = None;
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            let value = arguments
                .next()
                .ok_or_else(|| format!("{} needs a value", argument.to_string_lossy()))?;
            value
                .to_str()
                .ok_or_else(|| format!("`{}` is not valid UTF-8", value.to_string_lossy()))
        };
        match argument.to_str().unwrap_or_default() {
            "--entry" => {
                let text = value()?;
                let (row, column) = text
                    .split_once(',')
                    .ok_or_else(|| format!("`{text}` is not a pair of ports `i,j`"))?;
                options.entry = Some((port(row)?, port(column)?));
            }
            "--tdr" => options.tdr = Some(port(value()?)?),
            "--window" => {
                let text = value()?;
                let (name, window, beta) = match text {
                    "none" => ("none", Window::None, None),
                    "hann" => ("hann", Window::Hann, None),
                    "hamming" => ("hamming", Window::Hamming, None),
                    _ => {
                        let beta = text.strip_prefix("kaiser:").ok_or_else(|| {
                            format!(
                                "unknown window `{text}`; use none, hann, hamming or kaiser:BETA"
                            )
                        })?;
                        // Checked here because the library looks at the grid
                        // first, and an unusable grid need not be an error.
                        let beta = beta
                            .parse()
                            .ok()
                            .filter(|beta| (0.0..=MAX_KAISER_BETA).contains(beta))
                            .ok_or_else(|| {
                                format!("Kaiser beta `{beta}` is not from 0 to {MAX_KAISER_BETA}")
                            })?;
                        ("kaiser", Window::Kaiser(beta), Some(beta))
                    }
                };
                options.window = name;
                options.time.window = window;
                options.kaiser_beta = beta;
            }
            "--dc" => {
                (options.dc, options.time.dc) = match value()? {
                    "require" => ("require", DcHandling::Require),
                    "extrapolate" => ("extrapolate", DcHandling::Extrapolate),
                    other => {
                        return Err(format!(
                            "unknown DC handling `{other}`; use require or extrapolate"
                        ))
                    }
                };
            }
            "--max-points" => {
                let text = value()?;
                options.max_points = text
                    .parse()
                    .map_err(|_| format!("`{text}` is not a non-negative integer"))?;
            }
            _ if argument.as_encoded_bytes().starts_with(b"-") => {
                return Err(format!("unknown option `{}`", argument.to_string_lossy()));
            }
            _ => {
                if file.replace(PathBuf::from(argument)).is_some() {
                    return Err("more than one input file".to_owned());
                }
            }
        }
    }
    options.file = file.ok_or("missing input file")?;
    Ok(options)
}

/// Whether only the time responses, and not phase and delay, are impossible.
fn is_grid_error(error: TimeDomainError) -> bool {
    matches!(
        error,
        TimeDomainError::NonUniform { .. }
            | TimeDomainError::MissingDc { .. }
            | TimeDomainError::DcGap { .. }
            | TimeDomainError::TooLong
    )
}

/// The library's message in terms of the command line.
fn message(error: TimeDomainError, network: &Network) -> String {
    match error {
        TimeDomainError::NonUniform { sample } => format!(
            "the frequency grid is not uniform at {} Hz; resample the network first",
            network.frequencies()[sample]
        ),
        TimeDomainError::MissingDc { lowest } => {
            format!("the grid starts at {lowest} Hz, not at DC; see --dc extrapolate")
        }
        other => other.to_string(),
    }
}

/// What a response says besides its samples, and the kept ones as `item(k)`.
fn response_json(
    response: &TimeResponse,
    max_points: usize,
    item: impl Fn(usize) -> Value,
) -> Value {
    let total = response.time.len();
    let kept = total.min(max_points);
    // t = 0 is in the middle.
    let first = (total / 2).min(total - kept);
    let slice = first..first + kept;
    let times = &response.time[slice.clone()];
    let mut points = report_list(total, slice.map(item).collect());
    points["first_sample"] = json!(first);
    points["first_time_s"] = json!(times.first());
    points["last_time_s"] = json!(times.last());
    json!({
        "time_step_s": response.time_step,
        "extrapolation": response.extrapolation.map(|dc| {
            json!({"samples": dc.samples, "dc_value": dc.dc_value})
        }),
        // Adding 0 turns the -0 of an extrapolated DC sample into 0.
        "discarded_dc_imaginary": response.discarded_dc_imaginary + 0.0,
        "points": points,
    })
}

fn tdr_json(network: &Network, port: usize, options: &Options) -> Result<Value, TimeDomainError> {
    let profile = network.tdr_impedance(port - 1, &options.time)?;
    let reflection = &profile.reflection;
    let mut json = response_json(reflection, options.max_points, |k| {
        json!({
            "time_s": reflection.time[k],
            "reflection": reflection.values[k],
            "impedance_ohm": profile.impedance[k].map(number),
        })
    });
    json["port"] = json!(port);
    json["reference_ohm"] = json!(network.reference_impedances()[port - 1]);
    json["near_open"] = json!(profile.near_open.map(|open| {
        json!({
            "first_sample": open.first_sample,
            "first_time_s": reflection.time[open.first_sample],
            "count": open.count,
        })
    }));
    Ok(json)
}

pub fn report(options: &Options) -> Result<Value, String> {
    let network = read_file(&options.file, None)
        .map_err(|error| error.to_string())?
        .network;
    let ports = network.port_count();
    let (row, column) = options
        .entry
        .unwrap_or(if ports == 1 { (1, 1) } else { (2, 1) });
    // Checked here because the library's message counts ports from 0.
    for (option, port) in [("--entry", row), ("--entry", column)]
        .into_iter()
        .chain(options.tdr.map(|port| ("--tdr", port)))
    {
        if port > ports {
            return Err(format!(
                "{option}: port {port} is out of range for {ports} port(s)"
            ));
        }
    }
    let (i, j) = (row - 1, column - 1);
    let text = |error| message(error, &network);

    let phase = network.unwrapped_phase(i, j).map_err(text)?;
    let delay = network.group_delay(i, j).map_err(text)?;
    let undefined = |values: &[Option<f64>]| values.iter().filter(|v| v.is_none()).count();
    let points = network
        .frequencies()
        .iter()
        .zip(phase.iter().zip(&delay))
        .take(options.max_points)
        .map(|(hertz, (phase, delay))| {
            json!({
                "frequency_hz": hertz,
                "phase_rad": phase.map(number),
                "group_delay_s": delay.map(number),
            })
        })
        .collect();

    let responses = network
        .impulse_response(i, j, &options.time)
        .and_then(|impulse| Ok((impulse, network.step_response(i, j, &options.time)?)));
    let (time_response, time_unavailable) = match responses {
        Ok((impulse, step)) => {
            let json = response_json(&impulse, options.max_points, |k| {
                json!({
                    "time_s": impulse.time[k],
                    "impulse": impulse.values[k],
                    "step": step.values[k],
                })
            });
            (Some(json), None)
        }
        Err(error) if is_grid_error(error) && options.tdr.is_none() => (None, Some(text(error))),
        Err(error) => return Err(text(error)),
    };
    let tdr = options
        .tdr
        .map(|port| tdr_json(&network, port, options))
        .transpose()
        .map_err(text)?;

    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "command": "time",
        "ports": ports,
        "samples": network.sample_count(),
        "max_points": options.max_points,
        "entry": [row, column],
        "window": options.window,
        "kaiser_beta": options.kaiser_beta,
        "dc": options.dc,
        "undefined_phase_samples": undefined(&phase),
        "undefined_group_delay_samples": undefined(&delay),
        "points": report_list(network.sample_count(), points),
        "time_response": time_response,
        "time_unavailable": time_unavailable,
        "tdr": tdr,
    }))
}
