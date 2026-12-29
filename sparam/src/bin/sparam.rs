//! `sparam check`, `sparam inductor`, `sparam transformer` and `sparam pi`:
//! deterministic, bounded JSON reports of a Touchstone file. `sparam deembed`
//! writes a corrected two-port with an optional JSON report. `sparam fit`
//! writes a fitted passive SPICE subcircuit and a report; see [`fit`].
//! [`USAGE`] is the interface; [`SCHEMA_VERSION`] and that of [`fit`] change
//! when a field is removed or changes meaning.

use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use same_file::Handle;
use serde_json::{json, Value};
use sparam::checks::{
    self, Passivity, Reciprocity, DEFAULT_MAX_VIOLATIONS, DEFAULT_PASSIVITY_TOLERANCE,
    DEFAULT_RECIPROCITY_TOLERANCE,
};
use sparam::deembed::{deembed_open, deembed_open_short, deembed_short, deembed_short_open};
use sparam::network::{Complex, Network};
use sparam::passives::{self, Mode, TwoPortImpedance};
use sparam::touchstone::{read_file, write_string, WriteOptions};

#[path = "sparam/fit.rs"]
mod fit;
#[path = "sparam/publish.rs"]
mod publish;

use publish::{cannot_write, commit, OutputLock};

const SCHEMA_VERSION: u32 = 1;
const DEFAULT_MAX_POINTS: usize = 1000;
/// Most ports listed of one singular vector.
const MAX_VECTOR_PORTS: usize = 64;

const USAGE: &str = "\
usage: sparam check       <file.sNp> [options]
       sparam inductor    <file.s1p|file.s2p> [--mode se|diff] [options]
       sparam transformer <file.s2p> [options]
       sparam pi          <file.s2p> [options]
       sparam deembed     --method <open|short|open-short|short-open>
              --dut <meas.s2p> [--open <open.s2p>] [--short <short.s2p>]
              -o <dut.s2p> [--json <report.json>]
       sparam fit         <file.sNp> -o <out.sp> --report <fit.json> [fit options]

check       passivity and reciprocity of every sample; for a 2-port also
            K, |Delta|, mu, mu', MSG, MAG and Mason's U
inductor    L, R, Q, Q_max and the self-resonant frequency
transformer L_1, L_2, R_1, R_2, M, k, n, Q_1, Q_2 and G_max of a two-winding
            transformer: primary on port 1, secondary on port 2
pi          series L, R and shunt C, G of a two-port Pi model, the Q and
            self-resonance of each port and of the differential drive, and
            reciprocity and shunt conditioning figures
deembed     remove lumped pads and leads from the measurement --dut and write
            the corrected two-port to -o, in the references of --dut.
            open needs --open (shunt parasitics); short needs --short (series);
            open-short and short-open need both. open-short has the shunt
            parasitics nearer the probes, short-open the series ones. Standards
            a method does not use are rejected. Frequencies must match. Noise
            data is dropped. The -o name must end in .s2p. --json writes
            schema_version, command, method, ports and samples, to a file
            other than that of -o.
fit         fit an admittance model, enforce passivity and write it as a SPICE
            subcircuit (pins p1 .. pN ref) with a JSON report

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

fit options:
  -o, --output FILE     the subcircuit
  --report FILE         the JSON report
  --name NAME           subcircuit name [sparam_fit]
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
fit found no acceptable model (nothing written); 2 usage error, unreadable or
unfittable input, failed correction, or an output that cannot be written";

struct Options {
    command: Command,
    file: PathBuf,
    mode: Mode,
    strict_passivity: bool,
    strict_reciprocity: bool,
    max_violations: usize,
    max_points: usize,
    passivity_tolerance: f64,
    reciprocity_tolerance: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Command {
    Check,
    Inductor,
    Pi,
    Transformer,
}

fn parse(arguments: &[OsString]) -> Result<Options, String> {
    let mut arguments = arguments.iter();
    let command = match arguments.next() {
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
        max_violations: DEFAULT_MAX_VIOLATIONS,
        max_points: DEFAULT_MAX_POINTS,
        passivity_tolerance: DEFAULT_PASSIVITY_TOLERANCE,
        reciprocity_tolerance: DEFAULT_RECIPROCITY_TOLERANCE,
    };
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
            "--strict" => {
                options.strict_passivity = true;
                options.strict_reciprocity = true;
            }
            "--max-violations" => options.max_violations = count(value()?)?,
            "--max-points" => options.max_points = count(value()?)?,
            "--passivity-tol" => options.passivity_tolerance = tolerance(value()?)?,
            "--reciprocity-tol" => options.reciprocity_tolerance = tolerance(value()?)?,
            "--mode" if command == Command::Inductor => {
                options.mode = match value()? {
                    "se" => Mode::SingleEnded,
                    "diff" => Mode::Differential,
                    other => return Err(format!("unknown mode `{other}`")),
                }
            }
            other => {
                if let Some(checks) = other.strip_prefix("--strict=") {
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

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Open,
    Short,
    OpenShort,
    ShortOpen,
}

impl Method {
    const ALL: [Self; 4] = [Self::Open, Self::Short, Self::OpenShort, Self::ShortOpen];

    fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Short => "short",
            Self::OpenShort => "open-short",
            Self::ShortOpen => "short-open",
        }
    }
}

struct Deembed {
    method: Method,
    dut: PathBuf,
    open: Option<PathBuf>,
    short: Option<PathBuf>,
    output: PathBuf,
    json: Option<PathBuf>,
}

/// Parses the arguments after `deembed`.
fn parse_deembed(arguments: &[OsString]) -> Result<Deembed, String> {
    const FLAGS: [&str; 6] = ["--method", "--dut", "--open", "--short", "-o", "--json"];
    let mut values: [Option<&OsString>; 6] = [None; 6];
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        let flag = FLAGS
            .iter()
            .position(|flag| argument == flag)
            .ok_or_else(|| format!("unknown argument `{}`", argument.to_string_lossy()))?;
        let value = arguments
            .next()
            .ok_or_else(|| format!("{} needs a value", FLAGS[flag]))?;
        if values[flag].replace(value).is_some() {
            return Err(format!("{} given more than once", FLAGS[flag]));
        }
    }
    let [method, dut, open, short, output, json] = values;
    let method = method.ok_or("missing --method")?;
    let method = Method::ALL
        .into_iter()
        .find(|known| method == known.name())
        .ok_or_else(|| format!("unknown method `{}`", method.to_string_lossy()))?;
    for (flag, value, needed) in [
        ("--open", open, method != Method::Short),
        ("--short", short, method != Method::Open),
    ] {
        if needed != value.is_some() {
            let verb = if needed { "needs" } else { "does not use" };
            return Err(format!("method `{}` {verb} {flag}", method.name()));
        }
    }
    let output = PathBuf::from(output.ok_or("missing -o")?);
    // The output is version 1.x, which declares its port count in the name.
    if !output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("s2p"))
    {
        return Err("the -o file name must end in .s2p".to_owned());
    }
    Ok(Deembed {
        method,
        dut: dut.ok_or("missing --dut")?.into(),
        open: open.map(PathBuf::from),
        short: short.map(PathBuf::from),
        output,
        json: json.map(PathBuf::from),
    })
}

/// The open descriptor a path such as `/dev/stdout` or `/dev/fd/3` names,
/// duplicated so that writes share the caller's offset and append mode.
/// Opening such a path again would not, and renaming over what it resolves to
/// would replace the file behind the caller's handle.
#[cfg(unix)]
fn inherited_stream(path: &Path) -> io::Result<Option<File>> {
    use std::os::fd::{AsFd as _, BorrowedFd};

    let Ok(descriptors) = Path::new("/dev/fd").canonicalize() else {
        return Ok(None);
    };
    let mut link = path.to_owned();
    for _ in 0..=40 {
        let parent = link.parent().and_then(|parent| parent.canonicalize().ok());
        if parent.is_some_and(|parent| parent == descriptors) {
            let number = link
                .file_name()
                .and_then(|name| name.to_str()?.parse().ok());
            let Some(number @ 0..) = number else {
                return Ok(None);
            };
            // Fails if the descriptor is not open.
            link.metadata()?;
            let descriptor = match number {
                0 => io::stdin().as_fd().try_clone_to_owned(),
                1 => io::stdout().as_fd().try_clone_to_owned(),
                2 => io::stderr().as_fd().try_clone_to_owned(),
                // SAFETY: the descriptor was just seen to be open, and nothing
                // closes it before it is duplicated here.
                _ => unsafe { BorrowedFd::borrow_raw(number) }.try_clone_to_owned(),
            }?;
            return Ok(Some(descriptor.into()));
        }
        let Ok(next) = link.read_link() else { break };
        link.set_file_name(next);
    }
    Ok(None)
}

#[cfg(not(unix))]
fn inherited_stream(_: &Path) -> io::Result<Option<File>> {
    Ok(None)
}

/// One requested output, opened without touching what it holds. A stream has a
/// file and no lock. A regular file is replaced under its lock, and has no
/// file if it does not exist yet.
struct OutputFile {
    file: Option<File>,
    lock: Option<OutputLock>,
}

impl OutputFile {
    fn open(path: &Path, stream: Option<File>, first: Option<&OutputLock>) -> Result<Self, String> {
        let err = |e| cannot_write(path, &e);
        let streamed = |file| {
            Ok(Self {
                file: Some(file),
                lock: None,
            })
        };
        if let Some(file) = stream {
            return streamed(file);
        }
        // Pipes and devices need no staging.
        match path.metadata() {
            Ok(metadata) if !metadata.is_file() => {
                return streamed(File::options().write(true).open(path).map_err(err)?);
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(err(e)),
        }

        let target = output_target(path).map_err(err)?;
        if first.is_some_and(|lock| lock.protects(&target)) {
            return Err("-o and --json name the same file".into());
        }
        // Hold the lock from here through publication.
        let lock = OutputLock::acquire(&target)?;
        // An existing file must be one this user may write.
        let file = match File::options().write(true).open(&target) {
            Ok(file) => Some(file),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(err(e)),
        };
        Ok(Self {
            file,
            lock: Some(lock),
        })
    }

    fn identity(&self) -> io::Result<Option<Handle>> {
        self.file
            .as_ref()
            .map(|file| Handle::from_file(file.try_clone()?))
            .transpose()
    }
}

/// Follow the final link even when its target has yet to be created. A run
/// through the link must acquire the same lock as a run naming its target.
fn output_target(path: &Path) -> io::Result<PathBuf> {
    let mut target = path.to_owned();
    for _ in 0..=40 {
        match target.canonicalize() {
            Ok(existing) => return Ok(existing),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        match target.read_link() {
            Ok(link) => target.set_file_name(link),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(target),
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other("too many symbolic links in output path"))
}

fn read_network(path: &Path) -> Result<Network, String> {
    read_file(path, None)
        .map(|data| data.network)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))
}

fn run_deembed(options: &Deembed) -> Result<(), String> {
    let dut = read_network(&options.dut)?;
    let open = options.open.as_deref().map(read_network).transpose()?;
    let short = options.short.as_deref().map(read_network).transpose()?;
    let corrected = match (options.method, &open, &short) {
        (Method::Open, Some(open), _) => deembed_open(&dut, open),
        (Method::Short, _, Some(short)) => deembed_short(&dut, short),
        (Method::OpenShort, Some(open), Some(short)) => deembed_open_short(&dut, open, short),
        (Method::ShortOpen, Some(open), Some(short)) => deembed_short_open(&dut, short, open),
        _ => unreachable!("parse_deembed requires the standards of the method"),
    }
    .map_err(|error| error.to_string())?;
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "command": "deembed",
        "method": options.method.name(),
        "ports": corrected.port_count(),
        "samples": corrected.sample_count(),
    });
    let text = write_string(&corrected.into(), WriteOptions::default())
        .map_err(|error| error.to_string())?;
    write_outputs(options, &text, &format!("{report}\n"))
}

/// Write both outputs, leaving previous files as they were if either fails.
/// Regular files are staged and renamed into place. Streams cannot be, so they
/// are written once staging has succeeded and before any file is replaced.
fn write_outputs(options: &Deembed, network: &str, report: &str) -> Result<(), String> {
    let requested = [
        Some((options.output.as_path(), network)),
        options.json.as_deref().map(|path| (path, report)),
    ];
    // Duplicate inherited descriptors before opening anything that could take
    // one of their numbers.
    let requested = requested
        .into_iter()
        .flatten()
        .map(|(path, text)| {
            let stream = inherited_stream(path).map_err(|e| cannot_write(path, &e))?;
            Ok((path, text, stream))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut outputs: Vec<(&Path, &str, OutputFile)> = Vec::new();
    for (path, text, stream) in requested {
        let first_lock = outputs
            .first()
            .and_then(|(_, _, first)| first.lock.as_ref());
        let output = OutputFile::open(path, stream, first_lock)?;
        outputs.push((path, text, output));
    }
    if let [(a, _, first), (b, _, second)] = &outputs[..] {
        let first = first.identity().map_err(|e| cannot_write(a, &e))?;
        let second = second.identity().map_err(|e| cannot_write(b, &e))?;
        if first.is_some() && first == second {
            return Err("-o and --json name the same file".into());
        }
    }

    for (path, text, output) in &outputs {
        if let Some(lock) = &output.lock {
            let permissions = output
                .file
                .as_ref()
                .map(|file| file.metadata().map(|metadata| metadata.permissions()))
                .transpose()
                .map_err(|e| cannot_write(path, &e))?;
            lock.stage(text, permissions)?;
        }
    }
    for (path, text, output) in &mut outputs {
        if let (None, Some(file)) = (&output.lock, &mut output.file) {
            file.write_all(text.as_bytes())
                .map_err(|e| cannot_write(path, &e))?;
        }
    }

    // Close the files before renaming over them.
    let mut locks = outputs.into_iter().filter_map(|(_, _, output)| output.lock);
    if let Some(first) = locks.next() {
        commit(&first, locks.next().as_ref())?;
    }
    Ok(())
}

fn usage_error(message: &str) -> ExitCode {
    eprintln!("sparam: {message}\n\n{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    if arguments.iter().any(|a| a == "-h" || a == "--help") {
        return print(USAGE, ExitCode::SUCCESS);
    }
    if arguments.first().is_some_and(|a| a == "deembed") {
        return match parse_deembed(&arguments[1..]) {
            Ok(options) => match run_deembed(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err(message) => {
                    eprintln!("sparam: {message}");
                    ExitCode::from(2)
                }
            },
            Err(message) => usage_error(&message),
        };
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
    let options = match parse(&arguments) {
        Ok(options) => options,
        Err(message) => return usage_error(&message),
    };
    match report(&options) {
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
