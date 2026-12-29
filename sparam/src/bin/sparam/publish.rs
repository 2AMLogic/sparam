//! Staged replacement of up to two output files, shared by `fit` and
//! `deembed`.
//!
//! Each output is written in full to a private directory beside its
//! destination and then renamed into place, so a failed write leaves the
//! previous files alone. A reader of a destination sees the previous file or
//! the complete new one: nothing else is ever put at that path.
//!
//! The private directory, `.sparam-publish.<filename>`, is also the lock on
//! the output name. Each writer creates its own directly in the output
//! directory, so writers share nothing else there. A process killed during
//! publication can leave it for recovery.

use std::ffi::{OsStr, OsString};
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
const LOCK_PREFIX: &str = ".sparam-publish.";
const LONG_LOCK_PREFIX: &str = ".sparam-publish-long.";
/// The usual limit on the length of one path component.
const NAME_MAX: usize = 255;

/// The name of the lock directory of an output. It ends in the output's name,
/// so that two spellings the filesystem treats as one share a lock. A name too
/// long for that is hashed; [`commit`] still refuses to publish both outputs
/// to one file.
fn lock_name(name: &OsStr) -> OsString {
    if LOCK_PREFIX.len() + name.len() <= NAME_MAX {
        let mut lock = OsString::from(LOCK_PREFIX);
        lock.push(name);
        return lock;
    }
    // FNV-1a: every build of sparam must derive the same lock from a name.
    let hash = name
        .as_encoded_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{LONG_LOCK_PREFIX}{hash:016x}").into()
}

/// An output name held through publication, with its private staging
/// directory.
pub struct OutputLock {
    target: PathBuf,
    directory: PathBuf,
}

impl OutputLock {
    fn directory(target: &Path) -> io::Result<PathBuf> {
        let name = target
            .file_name()
            .ok_or_else(|| io::Error::other("missing output filename"))?;
        Ok(parent(target).join(lock_name(name)))
    }

    /// The second output can alias the first even if neither file exists yet.
    pub fn protects(&self, target: &Path) -> bool {
        Self::directory(target).is_ok_and(|other| same_file(&self.directory, &other))
    }

    pub fn acquire(target: &Path) -> Result<Self, String> {
        let directory = Self::directory(target).map_err(|e| cannot_write(target, &e))?;
        match create_private_dir(&directory) {
            Ok(()) => Ok(Self {
                target: target.to_owned(),
                directory,
            }),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(format!(
                "cannot write {}: output is locked ({})",
                target.display(),
                directory.display()
            )),
            Err(e) => Err(cannot_write(target, &e)),
        }
    }

    pub fn stage(&self, text: &str, permissions: Option<fs::Permissions>) -> Result<(), String> {
        stage(&self.directory.join(STAGED), text, permissions)
            .map_err(|e| cannot_write(&self.target, &e))
    }

    fn publish(&self) -> Result<(), String> {
        fs::rename(self.directory.join(STAGED), &self.target)
            .map_err(|error| cannot_write(&self.target, &error))
    }

    /// Keep the current file, if there is one, without moving it from its
    /// path.
    fn back_up(&self) -> io::Result<Option<PathBuf>> {
        if let Err(error) = self.target.symlink_metadata() {
            return match error.kind() {
                io::ErrorKind::NotFound => Ok(None),
                _ => Err(error),
            };
        }
        let backup = self.directory.join(BACKUP);
        // Not every filesystem has hard links.
        if fs::hard_link(&self.target, &backup).is_err() {
            if let Err(error) = fs::copy(&self.target, &backup) {
                let _ = fs::remove_file(&backup);
                return Err(error);
            }
        }
        Ok(Some(backup))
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
        // A backup is retained if restoring it failed.
        let _ = fs::remove_dir(&self.directory);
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

/// Publish the staged files while holding both output locks, each by one
/// rename. Restore the first destination if the second cannot be published.
pub fn commit(first: &OutputLock, second: Option<&OutputLock>) -> Result<(), String> {
    let Some(second) = second else {
        return first.publish();
    };
    let backup = first
        .back_up()
        .map_err(|error| cannot_write(&first.target, &error))?;
    let discard = || {
        if let Some(backup) = &backup {
            let _ = fs::remove_file(backup);
        }
    };
    if let Err(message) = first.publish() {
        discard();
        return Err(message);
    }
    // Both names absent until now can still turn out to be one file.
    let result = if backup.is_none() && same_file(&first.target, &second.target) {
        Err("the two outputs name the same file".to_owned())
    } else {
        second.publish()
    };
    let Err(mut message) = result else {
        discard();
        return Ok(());
    };
    let restored = match &backup {
        Some(backup) => fs::rename(backup, &first.target),
        None => fs::remove_file(&first.target),
    };
    if let Err(error) = restored {
        message.push_str(&format!(
            "; {} could not be restored: {error}",
            first.target.display()
        ));
        if let Some(backup) = &backup {
            message.push_str(&format!("; its contents are in {}", backup.display()));
        }
    }
    Err(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("sparam-{name}-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn a_name_is_locked_once_without_touching_it() {
        let directory = scratch("name-lock");
        for name in ["result.sp".to_owned(), "n".repeat(NAME_MAX)] {
            let target = directory.join(&name);
            let lock = OutputLock::acquire(&target).unwrap();
            let alias = directory.join(".").join(&name);
            assert!(lock.protects(&alias));
            assert!(OutputLock::acquire(&alias).is_err());
            assert!(!target.exists());
            drop(lock);
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        }
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn a_failed_second_rename_undoes_the_first() {
        let directory = scratch("commit");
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
                let deck = OutputLock::acquire(&deck).unwrap();
                let report = OutputLock::acquire(&report).unwrap();
                deck.stage("new deck", None).unwrap();
                // There is no staged report, so its rename fails.
                let failure = commit(&deck, Some(&report)).unwrap_err();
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

    // Windows can refuse to open a file while it is being replaced.
    #[cfg(unix)]
    #[test]
    fn a_replaced_output_is_never_absent_or_partial() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let directory = scratch("replace");
        let paths = [directory.join("out.s2p"), directory.join("report.json")];
        let text = "complete".repeat(1000);
        for path in &paths {
            fs::write(path, &text).unwrap();
        }
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    for path in &paths {
                        assert_eq!(fs::read_to_string(path).unwrap(), text);
                    }
                }
            });
            for round in 0..200 {
                let first = OutputLock::acquire(&paths[0]).unwrap();
                let second = OutputLock::acquire(&paths[1]).unwrap();
                first.stage(&text, None).unwrap();
                second.stage(&text, None).unwrap();
                commit(&first, (round % 2 == 0).then_some(&second)).unwrap();
            }
            done.store(true, Ordering::Relaxed);
        });
        fs::remove_dir_all(&directory).unwrap();
    }
}
