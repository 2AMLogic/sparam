//! `sparam check`, `sparam causality`, `sparam inductor`, `sparam transformer`
//! and `sparam pi`: deterministic, bounded JSON reports of a Touchstone file.
//! `sparam time`: phase, group delay, impulse, step and TDR responses; see [`time`].
//! `sparam fit`: a passive SPICE subcircuit fitted to it, with its report; see [`fit`].
//! [`USAGE`] is the interface; [`SCHEMA_VERSION`] and those of [`fit`] and
//! [`time`] change when a field is removed or changes meaning.

use std::ffi::OsString;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::{json, Value};
use sparam::causality::{kramers_kronig_residual, CausalityOptions, CausalityResidual};
use sparam::checks::{
    self, Passivity, Reciprocity, DEFAULT_MAX_VIOLATIONS, DEFAULT_PASSIVITY_TOLERANCE,
    DEFAULT_RECIPROCITY_TOLERANCE,
};
use sparam::network::{Complex, Network};
use sparam::passives::{self, Mode, TwoPortImpedance};
use sparam::touchstone::read_file;

#[path = "sparam/fit.rs"]
mod fit;
#[path = "sparam/time.rs"]
mod time;

const SCHEMA_VERSION: u32 = 1;
const DEFAULT_MAX_POINTS: usize = 1000;
/// Most ports listed of one singular vector.
const MAX_VECTOR_PORTS: usize = 64;

const USAGE: &str = "\
usage: sparam check       <file.sNp> [options]
       sparam causality   <file.sNp> [causality options]
       sparam inductor    <file.s1p|file.s2p> [--mode se|diff] [options]
       sparam transformer <file.s2p> [options]
       sparam pi          <file.s2p> [options]
       sparam time        <file.sNp> [time options]
       sparam fit         <file.sNp> -o <out.sp> --report <fit.json> [fit options]

check       passivity and reciprocity of every sample; for a 2-port also
            K, |Delta|, mu, mu', MSG, MAG and Mason's U
causality   Kramers-Kronig residual of every entry of the sampled data
inductor    L, R, Q, Q_max and the self-resonant frequency
transformer L_1, L_2, R_1, R_2, M, k, n, Q_1, Q_2 and G_max of a two-winding
            transformer: primary on port 1, secondary on port 2
pi          series L, R and shunt C, G of a two-port Pi model, the Q and
            self-resonance of each port and of the differential drive, and
            reciprocity and shunt conditioning figures
time        unwrapped phase, group delay, impulse and step response of one
            entry; with --tdr also the TDR impedance profile of a port
fit         fit a model, enforce passivity and write a SPICE subcircuit
            (pins p1 .. pN ref) with a JSON report

options of check, inductor, transformer and pi:
  --strict[=CHECKS]     exit 1 if a check fails. CHECKS is a comma-separated
                        list of `passivity` and `reciprocity`; default both.
                        Stability never fails. For an active device, use
                        neither or omit --strict.
  --max-violations N    most intervals and violating samples listed [20]
  --max-points N        most per-frequency entries listed [1000]
  --passivity-tol X     tolerance on sigma_max <= 1 [1e-8]
  --reciprocity-tol X   tolerance on max |S - S^T| [1e-6]

Lists that were cut carry \"truncated\": true; summaries always cover every
sample. A number is null if undefined and \"inf\" or \"-inf\" if infinite.
Gains are linear power ratios. Ports are numbered from 1. In transformer, M
and k are signed, n is the turns ratio secondary over primary, and G_max is
the maximum available gain, null unless the sample is unconditionally stable.

causality options:
  --strict              exit 1 if a residual is significant
  --subtractions Q      subtraction frequencies counted over both signs: even,
                        2 to 16 [8]
  --magnitude-bound M   assumed bound on |S_ij| above the highest sample [1]
  --max-violations N    most significant residuals listed [20]

causal is true if no residual is significant, i.e. exceeds its error estimate,
on this grid under the stated bound. It does not prove the data causal. The
subtraction samples and the highest frequency are not tested. Violations are
listed in order of sample, row and column; worst has the largest ratio of
|residual| to estimate, significant or not.

time options:
  --entry i,j           the entry S_ij: response port i, excitation port j
                        [1,1 for a one-port, else 2,1]
  --tdr PORT            also report the TDR impedance seen at PORT
  --window NAME         frequency window of the time responses: none, hann,
                        hamming or kaiser:BETA, BETA from 0 to 700 [hamming]
  --dc require|extrapolate
                        what to do if the grid starts above DC [require]
                        extrapolate fills the gap from the lowest two samples
                        and reports the number filled and the DC value
  --max-points N        most entries of each list [1000]

Impulse, step and TDR need a uniform grid from DC, or --dc extrapolate and a
gap below it of a whole number of steps. On other grids time_response is null
and time_unavailable says why; with --tdr that is an error. A response runs
from negative to positive time. If cut, it is kept from t = 0 on, and extends
before t = 0 only if all later samples fit. first_sample (counted from 0 over
the whole response), first_time_s and last_time_s state the kept slice.
impulse is the dimensionless weight of one time step, and step its cumulative
trapezoidal sum. Phase, group delay and impedance are null where undefined.

fit options:
  -o, --output FILE     the subcircuit
  --report FILE         the JSON report
  --name NAME           subcircuit name [sparam_fit]
  --formulation admittance|scattering
                        admittance (default) requires reciprocal data, finite
                        Y at every sample and realizable capacitor branches
                        scattering fits general S directly, including ideal
                        throughs, at the input's per-port references
  --real-poles N        fit order N + 2 * M from N real starting poles and
  --pole-pairs M        M conjugate pairs; an omitted count is 0

Without --real-poles and --pole-pairs the order is chosen deterministically:
orders 1 to 20 in turn, each as conjugate pairs (and one real pole if odd),
then from order 2 as real poles only, up to the first with an RMS S error of
at most 0.001, else the successful one with the smallest error. The report
records the order.

fit writes both files only if the emitted circuit has an RMS error
|S_model - S_sample| of at most 0.01 (over all samples and entries, at the
input's references); otherwise neither is created or changed. The report also
has the maximum of that error, the magnitude error in dB and the phase error
in degrees wrapped into (-180, 180]. Entries with |S| below 0.001 in the
sample or the model have no dB or phase error and are counted.

exit status: 0 output written; 1 a --strict check failed (report written), or
fit found no acceptable model (nothing written); 2 usage error, unreadable,
untestable or unfittable input, or an output that cannot be written";

struct Options {
    command: Command,
    file: PathBuf,
    mode: Mode,
    strict_passivity: bool,
    strict_reciprocity: bool,
    strict_causality: bool,
    causality: CausalityOptions,
    max_violations: usize,
    max_points: usize,
    passivity_tolerance: f64,
    reciprocity_tolerance: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Command {
    Causality,
    Check,
    Inductor,
    Pi,
    Transformer,
}

fn parse(arguments: &[OsString]) -> Result<Options, String> {
    let mut arguments = arguments.iter();
    let command = match arguments.next() {
        Some(name) if name == "causality" => Command::Causality,
        Some(name) if name == "check" => Command::Check,
        Some(name) if name == "inductor" => Command::Inductor,
        Some(name) if name == "pi" => Command::Pi,
        Some(name) if name == "transformer" => Command::Transformer,
        Some(other) => return Err(format!("unknown command `{}`", other.to_string_lossy())),
        None => return Err("missing command".to_owned()),
    };
    let mut options = Options {
        command,
        file: PathBuf::new(),
        mode: Mode::SingleEnded,
        strict_passivity: false,
        strict_reciprocity: false,
        strict_causality: false,
        causality: CausalityOptions::default(),
        max_violations: DEFAULT_MAX_VIOLATIONS,
        max_points: DEFAULT_MAX_POINTS,
        passivity_tolerance: DEFAULT_PASSIVITY_TOLERANCE,
        reciprocity_tolerance: DEFAULT_RECIPROCITY_TOLERANCE,
    };
    let causality = command == Command::Causality;
    let mut file = None;
    while let Some(argument) = arguments.next() {
        let mut value = || {
            let value = arguments
                .next()
                .ok_or_else(|| format!("{} needs a value", argument.to_string_lossy()))?;
            value
                .to_str()
                .ok_or_else(|| format!("`{}` is not valid UTF-8", value.to_string_lossy()))
        };
        let count = |text: &str| {
            text.parse::<usize>()
                .map_err(|_| format!("`{text}` is not a non-negative integer"))
        };
        let tolerance = |text: &str| {
            text.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| format!("`{text}` is not a finite non-negative number"))
        };
        // Options are text. The input file is any path the system accepts.
        match argument.to_str().unwrap_or_default() {
            "--strict" if causality => options.strict_causality = true,
            "--strict" => {
                options.strict_passivity = true;
                options.strict_reciprocity = true;
            }
            "--max-violations" => options.max_violations = count(value()?)?,
            "--max-points" if !causality => options.max_points = count(value()?)?,
            "--passivity-tol" if !causality => {
                options.passivity_tolerance = tolerance(value()?)?;
            }
            "--reciprocity-tol" if !causality => {
                options.reciprocity_tolerance = tolerance(value()?)?;
            }
            "--subtractions" if causality => options.causality.subtractions = count(value()?)?,
            // The library rejects a bound that is not finite and positive.
            "--magnitude-bound" if causality => {
                let text = value()?;
                options.causality.magnitude_bound = text
                    .parse()
                    .map_err(|_| format!("`{text}` is not a number"))?;
            }
            "--mode" if command == Command::Inductor => {
                options.mode = match value()? {
                    "se" => Mode::SingleEnded,
                    "diff" => Mode::Differential,
                    other => return Err(format!("unknown mode `{other}`")),
                }
            }
            other => {
                if let Some(checks) = other.strip_prefix("--strict=").filter(|_| !causality) {
                    for check in checks.split(',') {
                        match check {
                            "passivity" => options.strict_passivity = true,
                            "reciprocity" => options.strict_reciprocity = true,
                            _ => return Err(format!("unknown check `{check}`")),
                        }
                    }
                } else if argument.as_encoded_bytes().starts_with(b"-") {
                    return Err(format!("unknown option `{}`", argument.to_string_lossy()));
                } else if file.replace(PathBuf::from(argument)).is_some() {
                    return Err("more than one input file".to_owned());
                }
            }
        }
    }
    options.file = file.ok_or("missing input file")?;
    Ok(options)
}

/// A finite number, `"inf"`, `"-inf"`, or null for NaN.
fn number(value: f64) -> Value {
    if value == f64::INFINITY {
        json!("inf")
    } else if value == f64::NEG_INFINITY {
        json!("-inf")
    } else {
        // serde_json writes NaN as null.
        json!(value)
    }
}

/// The retained items, with the total and whether any were left out.
fn report_list(total: usize, items: Vec<Value>) -> Value {
    json!({
        "total": total,
        "truncated": items.len() < total,
        "items": items,
    })
}

/// The largest entries of a singular vector, in port order.
fn vector(entries: &[Complex<f64>]) -> Value {
    let mut ports: Vec<_> = (0..entries.len()).collect();
    // The sort is stable: the lower port wins a tie.
    ports.sort_by(|&a, &b| entries[b].norm_sqr().total_cmp(&entries[a].norm_sqr()));
    ports.truncate(MAX_VECTOR_PORTS);
    ports.sort_unstable();
    json!({
        "total": entries.len(),
        "truncated": entries.len() > MAX_VECTOR_PORTS,
        "items": ports.iter().map(|&port| json!({
            "port": port + 1,
            "re": number(entries[port].re),
            "im": number(entries[port].im),
        })).collect::<Vec<_>>(),
    })
}

fn passivity_json(report: &Passivity, options: &Options) -> Value {
    let worst = report.worst.as_ref().map(|(hertz, dominant)| {
        json!({
            "frequency_hz": hertz,
            "sigma_max": number(dominant.sigma),
            "input": vector(&dominant.input),
            "output": vector(&dominant.output),
        })
    });
    json!({
        "passive": report.passive,
        "tolerance": options.passivity_tolerance,
        "max_sigma": report.max_sigma.map(|(sigma, hertz)| {
            json!({"sigma_max": number(sigma), "frequency_hz": hertz})
        }),
        "violating_samples": report.violating_samples,
        "undetermined_samples": report.undetermined_samples,
        "worst_violation": worst,
        "intervals": report_list(report.total_intervals, report.intervals.iter().map(|run| {
            json!({
                "start_hz": run.start_hz,
                "stop_hz": run.stop_hz,
                "samples": run.samples,
                "max_sigma": number(run.max_sigma),
                "max_sigma_hz": run.max_sigma_hz,
            })
        }).collect()),
    })
}

fn reciprocity_json(report: &Reciprocity, options: &Options) -> Value {
    let asymmetry = |a: &checks::Asymmetry| {
        json!({
            "frequency_hz": a.frequency_hz,
            "magnitude": number(a.magnitude),
            "ports": [a.ports.0 + 1, a.ports.1 + 1],
        })
    };
    json!({
        "reciprocal": report.reciprocal,
        "tolerance": options.reciprocity_tolerance,
        "worst": report.worst.as_ref().map(asymmetry),
        "violations": report_list(report.violating_samples, report.violations.iter().map(asymmetry).collect()),
    })
}

/// The causality report, and whether it has a significant residual.
fn causality_json(network: &Network, options: &Options) -> Result<(Value, bool), String> {
    let report =
        kramers_kronig_residual(network, &options.causality).map_err(|error| error.to_string())?;
    let frequencies = network.frequencies();
    let entry = |sample: usize, row: usize, column: usize, r: CausalityResidual| {
        json!({
            "ports": [row + 1, column + 1],
            "frequency_hz": frequencies[sample],
            "residual_re": number(r.residual.re),
            "residual_im": number(r.residual.im),
            "residual_magnitude": number(r.residual.norm()),
            "truncation": number(r.truncation),
            "discretization": number(r.discretization),
            "estimate": number(r.estimate()),
            "ratio": number(r.residual.norm() / r.estimate()),
        })
    };
    let ports = report.port_count();
    let mut tested = 0;
    let mut violations = Vec::new();
    for sample in 0..report.sample_count() {
        for row in 0..ports {
            for column in 0..ports {
                let Some(residual) = report.residual(sample, row, column) else {
                    continue;
                };
                tested += 1;
                if residual.is_significant() && violations.len() < options.max_violations {
                    violations.push(entry(sample, row, column, residual));
                }
            }
        }
    }
    let significant = report.significant_count();
    let subtraction_frequencies: Vec<f64> = report
        .subtraction_samples()
        .iter()
        .map(|&sample| frequencies[sample])
        .collect();
    let json = json!({
        "schema_version": SCHEMA_VERSION,
        "command": "causality",
        "ports": ports,
        "samples": report.sample_count(),
        "subtractions": options.causality.subtractions,
        "magnitude_bound": options.causality.magnitude_bound,
        "max_violations": options.max_violations,
        "subtraction_frequencies_hz": subtraction_frequencies,
        "tested_entries": tested,
        "significant_violations": significant,
        "causal": significant == 0,
        "worst": report.worst().map(|(sample, row, column, r)| entry(sample, row, column, r)),
        "violations": report_list(significant, violations),
    });
    Ok((json, significant > 0))
}

/// The two-port figures of every sample, `None` for other port counts.
fn stability_json(network: &Network, options: &Options) -> Option<Value> {
    if network.port_count() != 2 {
        return None;
    }
    let mut points = Vec::new();
    let mut not_stable = 0;
    let mut min_mu: Option<(f64, f64)> = None;
    for (&hertz, s) in network.frequencies().iter().zip(network.matrices()) {
        let f = checks::two_port_figures(s).ok()?;
        not_stable += usize::from(!f.unconditionally_stable);
        if !f.mu.is_nan() && min_mu.is_none_or(|(mu, _)| f.mu.total_cmp(&mu).is_lt()) {
            min_mu = Some((f.mu, hertz));
        }
        if points.len() < options.max_points {
            points.push(json!({
                "frequency_hz": hertz,
                "k": number(f.k),
                "delta_magnitude": number(f.delta_magnitude),
                "mu": number(f.mu),
                "mu_prime": number(f.mu_prime),
                "unconditionally_stable": f.unconditionally_stable,
                "msg": number(f.msg),
                "mag": f.mag.map(number),
                "u": number(f.u),
            }));
        }
    }
    Some(json!({
        "unconditionally_stable": not_stable == 0,
        "samples_not_unconditionally_stable": not_stable,
        "min_mu": min_mu.map(|(mu, hz)| json!({"mu": number(mu), "frequency_hz": hz})),
        "points": report_list(network.sample_count(), points),
    }))
}

/// The Pi model of a two-port; see `sparam::passives`.
fn pi_json(report: &mut Value, network: &Network, options: &Options) -> Result<(), String> {
    let model = passives::extract_pi_model_with_limit(network, options.max_points)
        .map_err(|error| error.to_string())?;
    let shunt = |summary: &passives::PiConditioning| {
        json!({
            "ill_conditioned_samples": summary.ill_conditioned_samples,
            "min": summary.min.map(|(metric, hertz)| {
                json!({"metric": number(metric), "frequency_hz": hertz})
            }),
        })
    };
    let points = model
        .points
        .iter()
        .map(|p| {
            let warnings: Vec<_> = ["ill_conditioned_shunt_1", "ill_conditioned_shunt_2"]
                .into_iter()
                .zip(p.ill_conditioned())
                .filter_map(|(name, flagged)| flagged.then_some(name))
                .collect();
            json!({
                "frequency_hz": p.frequency_hz,
                "l_s_h": number(p.l_s_h),
                "r_s_ohm": number(p.r_s_ohm),
                "c_p1_f": number(p.c_p1_f),
                "g_p1_s": number(p.g_p1_s),
                "c_p2_f": number(p.c_p2_f),
                "g_p2_s": number(p.g_p2_s),
                "q_1": number(p.q_1),
                "q_2": number(p.q_2),
                "q_diff": number(p.q_diff),
                "reciprocity_residual": number(p.reciprocity_residual),
                "conditioning_1": p.conditioning[0].map(number),
                "conditioning_2": p.conditioning[1].map(number),
                "warnings": warnings,
            })
        })
        .collect();
    report["srf_hz"] = json!({
        "port_1": model.srf_port_1_hz,
        "port_2": model.srf_port_2_hz,
        "differential": model.srf_differential_hz,
    });
    report["conditioning"] = json!({
        "threshold": passives::PI_CONDITIONING_THRESHOLD,
        "shunt_1": shunt(&model.conditioning[0]),
        "shunt_2": shunt(&model.conditioning[1]),
    });
    report["max_reciprocity_residual"] = json!(model
        .max_reciprocity_residual
        .map(|(residual, hertz)| { json!({"residual": number(residual), "frequency_hz": hertz}) }));
    report["points"] = report_list(model.total_points, points);
    Ok(())
}

/// The report, and whether a requested `--strict` check failed.
fn report(options: &Options) -> Result<(Value, bool), String> {
    let network = read_file(&options.file, None)
        .map_err(|error| error.to_string())?
        .network;
    if options.command == Command::Causality {
        let (report, significant) = causality_json(&network, options)?;
        return Ok((report, options.strict_causality && significant));
    }
    let passivity = checks::passivity_with_limit(
        &network,
        options.passivity_tolerance,
        options.max_violations,
    )
    .map_err(|error| error.to_string())?;
    let reciprocity = checks::reciprocity_with_limit(
        &network,
        options.reciprocity_tolerance,
        options.max_violations,
    )
    .map_err(|error| error.to_string())?;
    let failed = (options.strict_passivity && !passivity.passive)
        || (options.strict_reciprocity && !reciprocity.reciprocal);
    let mut report = json!({
        "schema_version": SCHEMA_VERSION,
        "ports": network.port_count(),
        "samples": network.sample_count(),
        "max_violations": options.max_violations,
        "max_points": options.max_points,
        "passivity": passivity_json(&passivity, options),
        "reciprocity": reciprocity_json(&reciprocity, options),
    });
    match options.command {
        Command::Causality => unreachable!("reported above"),
        Command::Pi => {
            report["command"] = json!("pi");
            pi_json(&mut report, &network, options)?;
        }
        Command::Check => {
            report["command"] = json!("check");
            report["stability"] = json!(stability_json(&network, options));
        }
        Command::Inductor => {
            let extraction =
                passives::extract_with_limit(&network, options.mode, options.max_points)
                    .map_err(|error| error.to_string())?;
            report["command"] = json!("inductor");
            report["mode"] = json!(match options.mode {
                Mode::SingleEnded => "se",
                Mode::Differential => "diff",
            });
            report["q_max"] = json!(extraction
                .q_max
                .map(|(q, hertz)| json!({"q": number(q), "frequency_hz": hertz})));
            report["srf_hz"] = json!(extraction.srf_hz);
            report["points"] = report_list(
                extraction.total_points,
                extraction
                    .points
                    .iter()
                    .map(|p| {
                        json!({
                            "frequency_hz": p.frequency_hz,
                            "z_re_ohm": p.impedance.map(|z| number(z.re)),
                            "z_im_ohm": p.impedance.map(|z| number(z.im)),
                            "l_h": number(p.inductance_h),
                            "r_ohm": number(p.resistance_ohm),
                            "q": number(p.q),
                        })
                    })
                    .collect(),
            );
        }
        Command::Transformer => {
            let extraction = passives::extract_transformer_with_limit(&network, options.max_points)
                .map_err(|error| error.to_string())?;
            report["command"] = json!("transformer");
            report["undefined_samples"] = json!(extraction.undefined_samples);
            report["undefined_g_max_samples"] = json!(extraction.undefined_g_max_samples);
            report["points"] = report_list(
                extraction.total_points,
                extraction
                    .points
                    .iter()
                    .map(|p| {
                        let real = |entry: fn(TwoPortImpedance) -> Complex<f64>| {
                            p.impedance.map(|z| number(entry(z).re))
                        };
                        let imaginary = |entry: fn(TwoPortImpedance) -> Complex<f64>| {
                            p.impedance.map(|z| number(entry(z).im))
                        };
                        json!({
                            "frequency_hz": p.frequency_hz,
                            "z11_re_ohm": real(|z| z.z11),
                            "z11_im_ohm": imaginary(|z| z.z11),
                            "z12_re_ohm": real(|z| z.z12),
                            "z12_im_ohm": imaginary(|z| z.z12),
                            "z21_re_ohm": real(|z| z.z21),
                            "z21_im_ohm": imaginary(|z| z.z21),
                            "z22_re_ohm": real(|z| z.z22),
                            "z22_im_ohm": imaginary(|z| z.z22),
                            "l1_h": number(p.l1_h),
                            "l2_h": number(p.l2_h),
                            "r1_ohm": number(p.r1_ohm),
                            "r2_ohm": number(p.r2_ohm),
                            "m_h": number(p.m_h),
                            "k": number(p.k),
                            "n": number(p.n),
                            "q1": number(p.q1),
                            "q2": number(p.q2),
                            "g_max": p.g_max.map(number),
                        })
                    })
                    .collect(),
            );
        }
    }
    Ok((report, failed))
}

fn main() -> ExitCode {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    if arguments.iter().any(|a| a == "-h" || a == "--help") {
        return print(USAGE, ExitCode::SUCCESS);
    }
    if arguments.first().is_some_and(|name| name == "fit") {
        return match fit::run(&arguments[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                eprintln!("sparam: {}", failure.message);
                if failure.usage {
                    eprintln!("\n{USAGE}");
                }
                ExitCode::from(failure.status)
            }
        };
    }
    let usage_error = |message: String| {
        eprintln!("sparam: {message}\n\n{USAGE}");
        ExitCode::from(2)
    };
    let result = if arguments.first().is_some_and(|name| name == "time") {
        match time::parse(&arguments[1..]) {
            Ok(options) => time::report(&options).map(|report| (report, false)),
            Err(message) => return usage_error(message),
        }
    } else {
        match parse(&arguments) {
            Ok(options) => report(&options),
            Err(message) => return usage_error(message),
        }
    };
    match result {
        Ok((report, failed)) => print(&report.to_string(), ExitCode::from(u8::from(failed))),
        Err(message) => {
            eprintln!("sparam: {message}");
            ExitCode::from(2)
        }
    }
}

fn print(text: &str, status: ExitCode) -> ExitCode {
    match writeln!(std::io::stdout(), "{text}") {
        Ok(()) => status,
        Err(error) => {
            eprintln!("sparam: cannot write the report: {error}");
            ExitCode::from(2)
        }
    }
}
