//! Staged replacement of up to two output files, shared by `fit` and
//! `deembed`.
//!
//! Each output is written in full to a private directory beside its
//! destination and then renamed into place, so a failed write leaves the
//! previous files alone. A process killed during publication can leave the
//! output's `.sparam-publish/<filename>` directory for recovery.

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
    #[cfg(not(unix))]
    if let Ok(same) = same_file::is_same_file(a, b) {
        return same;
    }
    resolve(a) == resolve(b)
}

pub fn cannot_write(path: &Path, error: &io::Error) -> String {
    format!("cannot write {}: {error}", path.display())
}

const STAGED: &str = "new";
const BACKUP: &str = "old";
const LOCKS: &str = ".sparam-publish";

/// One private staging directory per output name. Using the name as a whole
/// path component preserves the filesystem's case rules and filename limit.
pub struct OutputLock {
    target: PathBuf,
    directory: PathBuf,
}

impl OutputLock {
    fn directory(target: &Path) -> io::Result<PathBuf> {
        let name = target
            .file_name()
            .ok_or_else(|| io::Error::other("missing output filename"))?;
        Ok(parent(target).join(LOCKS).join(name))
    }

    /// The second output can alias the first even if neither file exists yet.
    pub fn protects(&self, target: &Path) -> bool {
        Self::directory(target).is_ok_and(|other| same_file(&self.directory, &other))
    }

    pub fn acquire(target: &Path) -> Result<Self, String> {
        let directory = Self::directory(target).map_err(|e| cannot_write(target, &e))?;
        let root = parent(&directory);
        loop {
            match fs::create_dir(root) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    match fs::symlink_metadata(root) {
                        Ok(metadata) if metadata.is_dir() => {}
                        Ok(_) => {
                            return Err(format!(
                                "cannot write {}: {} is not a staging directory",
                                target.display(),
                                root.display()
                            ))
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => return Err(cannot_write(target, &e)),
                    }
                }
                Err(e) => return Err(cannot_write(target, &e)),
            }
            match create_private_dir(&directory) {
                Ok(()) => {
                    return Ok(Self {
                        target: target.to_owned(),
                        directory,
                    })
                }
                // The last concurrent publisher can remove the empty root
                // between the two directory creations.
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    return Err(format!(
                        "cannot write {}: output is locked ({})",
                        target.display(),
                        directory.display()
                    ));
                }
                Err(e) => {
                    let _ = fs::remove_dir(root);
                    return Err(cannot_write(target, &e));
                }
            }
        }
    }

    pub fn stage(&self, text: &str, permissions: Option<fs::Permissions>) -> Result<(), String> {
        stage(&self.directory.join(STAGED), text, permissions)
            .map_err(|e| cannot_write(&self.target, &e))
    }
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    fs::create_dir(path)
}

impl Drop for OutputLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.directory.join(STAGED));
        // A backup is retained if restoring it failed. Other outputs may
        // still have their own staging directories under the shared root.
        let _ = fs::remove_dir(&self.directory);
        let _ = fs::remove_dir(parent(&self.directory));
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
pub struct Destination {
    pub lock: OutputLock,
    pub remove_on_drop: bool,
}

impl Destination {
    pub fn reserve(lock: OutputLock, vacant: bool) -> io::Result<Self> {
        if vacant {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                options.mode(0o600);
            }
            options.open(&lock.target)?;
        }
        Ok(Self {
            lock,
            remove_on_drop: vacant,
        })
    }
}

impl Drop for Destination {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = fs::remove_file(&self.lock.target);
        }
    }
}

/// Publish the staged files while holding both output locks. Restore the
/// first destination if the second cannot be published.
pub fn commit(first: &mut Destination, second: Option<&mut Destination>) -> Result<(), String> {
    let backup = first.lock.directory.join(BACKUP);
    let first_path = &first.lock.target;
    let had_first = !first.remove_on_drop;
    if had_first {
        fs::rename(first_path, &backup).map_err(|error| cannot_write(first_path, &error))?;
    }
    let publish = |output: &OutputLock| {
        fs::rename(output.directory.join(STAGED), &output.target)
            .map_err(|error| cannot_write(&output.target, &error))
    };
    let result = publish(&first.lock).and_then(|()| match second {
        Some(second) => publish(&second.lock).map(|()| second.remove_on_drop = false),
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
                if let Err(error) = fs::rename(&backup, first_path) {
                    message.push_str(&format!(
                        "; {} could not be restored: {error}; its contents are in {}",
                        first_path.display(),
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
        let lock = OutputLock::acquire(&deck).unwrap();
        let reservation = Destination::reserve(lock, true).unwrap();
        let alias = directory.join(".").join("result.sp");
        assert!(reservation.lock.protects(&alias));
        assert!(OutputLock::acquire(&alias).is_err());
        let error = fs::File::create_new(&alias).unwrap_err();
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
                let mut deck =
                    Destination::reserve(OutputLock::acquire(&deck).unwrap(), old_deck.is_none())
                        .unwrap();
                let mut report = Destination::reserve(
                    OutputLock::acquire(&report).unwrap(),
                    old_report.is_none(),
                )
                .unwrap();
                deck.lock.stage("new deck", None).unwrap();
                // There is no staged report, so its rename fails.
                let failure = commit(&mut deck, Some(&mut report)).unwrap_err();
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
