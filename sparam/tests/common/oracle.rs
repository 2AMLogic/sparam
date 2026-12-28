//! Interpreter and availability checks shared by the scikit-rf oracle tests.

use std::io::{ErrorKind, Write as _};
use std::process::Command;

const ORACLE_DIRECTORY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/oracle");

fn required() -> bool {
    std::env::var_os("SPARAM_REQUIRE_SKRF").is_some_and(|value| !value.is_empty() && value != "0")
}

pub fn python() -> Command {
    let interpreter = std::env::var_os("SPARAM_ORACLE_PYTHON").unwrap_or("python3".into());
    let mut command = Command::new(interpreter);
    command.current_dir(ORACLE_DIRECTORY);
    command
}

/// Whether the interpreter exists and can find `skrf`. Anything else that goes
/// wrong is a failure, not an absence.
fn installed() -> bool {
    const PROBE: &str =
        "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('skrf') else 3)";
    match python().args(["-c", PROBE]).status() {
        Ok(status) if status.success() => true,
        Ok(status) if status.code() == Some(3) => false,
        Ok(status) => panic!("the oracle interpreter failed while looking for skrf: {status}"),
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => panic!("cannot run the oracle interpreter: {error}"),
    }
}

/// `true` if the test `name` has to be skipped.
pub fn skipped(name: &str) -> bool {
    if installed() {
        return false;
    }
    assert!(
        !required(),
        "SPARAM_REQUIRE_SKRF is set but scikit-rf is not available"
    );
    // Written to the handle directly: libtest captures `eprintln!` of passing
    // tests, and a skip has to be visible.
    #[allow(clippy::explicit_write)]
    writeln!(
        std::io::stderr(),
        "SKIPPED {name}: scikit-rf is not available (see README.md, Correctness)"
    )
    .unwrap();
    true
}
