//! Staged replacement of up to two output files, shared by `fit` and
//! `deembed`.
//!
//! Each output is written in full to a private directory beside its
//! destination and then renamed into place, so a failed write leaves the
//! previous files alone. A process killed during publication can leave the
//! directory's `.sparam-fit.lock` and any staged or backed-up files for
//! recovery.

use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

fn parent(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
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

/// Whether two paths name the same file.
pub fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(a), Ok(b)) = (fs::metadata(a), fs::metadata(b)) {
            return (a.dev(), a.ino()) == (b.dev(), b.ino());
        }
    }
    resolve(a) == resolve(b)
}

pub fn cannot_write(path: &Path, error: &io::Error) -> String {
    format!("cannot write {}: {error}", path.display())
}

pub const STAGED_FIRST: &str = "first.new";
pub const STAGED_SECOND: &str = "second.new";
const BACKUP_FIRST: &str = "first.old";

/// Creating a directory is exclusive, including through another path to the
/// same parent. The lock also provides private staging on the destination
/// filesystem, even when the two outputs are on different filesystems.
pub struct OutputDirectory(pub PathBuf);

impl OutputDirectory {
    pub fn lock(destination: &Path) -> Result<Self, String> {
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
                format!(
                    "cannot write {}: output directory is locked ({})",
                    destination.display(),
                    path.display()
                )
            } else {
                cannot_write(destination, &error)
            }
        })?;
        Ok(Self(path))
    }
}

/// Lock the directory of each output, once if the two share it.
pub fn lock_directories(
    first: &Path,
    second: Option<&Path>,
) -> Result<(OutputDirectory, Option<OutputDirectory>), String> {
    let lock = OutputDirectory::lock(first)?;
    let other = match second {
        Some(second) if !same_file(parent(first), parent(second)) => {
            Some(OutputDirectory::lock(second)?)
        }
        _ => None,
    };
    Ok((lock, other))
}

impl Drop for OutputDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join(STAGED_FIRST));
        let _ = fs::remove_file(self.0.join(STAGED_SECOND));
        // A backup is retained if restoring it failed.
        let _ = fs::remove_dir(&self.0);
    }
}

pub fn stage(path: &Path, text: &str, permissions: Option<fs::Permissions>) -> io::Result<()> {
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
pub struct Destination<'a> {
    pub path: &'a Path,
    pub remove_on_drop: bool,
}

impl<'a> Destination<'a> {
    pub fn reserve(path: &'a Path, vacant: bool) -> io::Result<Self> {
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

/// Publish the staged files under the directory locks, restoring the first
/// destination if the second cannot be published.
pub fn commit(
    first: &mut Destination<'_>,
    first_directory: &Path,
    second: Option<(&mut Destination<'_>, &Path)>,
) -> Result<(), String> {
    let backup = first_directory.join(BACKUP_FIRST);
    let had_first = !first.remove_on_drop;
    if had_first {
        fs::rename(first.path, &backup).map_err(|error| cannot_write(first.path, &error))?;
    }
    let publish = |directory: &Path, name: &str, destination: &Path| {
        fs::rename(directory.join(name), destination)
            .map_err(|error| cannot_write(destination, &error))
    };
    let result = publish(first_directory, STAGED_FIRST, first.path).and_then(|()| match second {
        Some((second, directory)) => {
            publish(directory, STAGED_SECOND, second.path).map(|()| second.remove_on_drop = false)
        }
        None => Ok(()),
    });
    match result {
        Ok(()) => {
            first.remove_on_drop = false;
            if had_first {
                let _ = fs::remove_file(backup);
            }
            Ok(())
        }
        Err(mut message) => {
            if had_first {
                if let Err(error) = fs::rename(&backup, first.path) {
                    message.push_str(&format!(
                        "; {} could not be restored: {error}; its contents are in {}",
                        first.path.display(),
                        backup.display()
                    ));
                }
            }
            Err(message)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                stage(&lock.0.join(STAGED_FIRST), "new deck", None).unwrap();
                // There is no staged report, so its rename fails.
                let failure = commit(&mut deck, &lock.0, Some((&mut report, &lock.0))).unwrap_err();
                assert!(failure.contains("fit.json"), "{failure}");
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
