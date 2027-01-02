//! The `sparam` binary on a Touchstone file: its raw output, exit status and
//! JSON report, shared by the CLI test suites.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

/// Writes a fixture of hertz, real/imaginary, 50 Ω data.
pub fn fixture(name: &str, records: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, format!("# Hz S RI R 50\n{records}")).unwrap();
    path
}

pub fn sparam(args: &[&str], file: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sparam"))
        .args(args)
        .arg(file)
        .output()
        .unwrap()
}

pub fn report(args: &[&str], file: &PathBuf, status: i32) -> Value {
    let output = sparam(args, file);
    assert_eq!(output.status.code(), Some(status), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}
