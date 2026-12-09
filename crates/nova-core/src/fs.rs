//! Byte-level filesystem primitives (`std::fs`).
//!
//! Raw bytes only: read, write, append, open, create. No path policy, no
//! canonicalization policy, no permission checks beyond what `std::fs`
//! performs, and no application semantics. Callers map `std::io::Error`
//! to their own diagnostics.
//!
//! [`File`] is the one streaming handle in this crate, used by the
//! weight arena to read large artefacts in chunks without loading them
//! into memory.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Opens `path` for reading.
pub fn open(path: &Path) -> std::io::Result<File> {
    std::fs::File::open(path).map(|inner| File { inner })
}

/// Reads the whole file into memory.
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    std::fs::read(path)
}

/// Reads the file as a UTF-8 string.
pub fn read_to_string(path: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(path)
}

/// Writes `bytes` to `path`, truncating any existing contents.
pub fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, bytes)
}

/// Appends `bytes` to the end of `path`; creates the file when it does
/// not exist.
pub fn append(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    file.write_all(bytes)
}

/// Creates `path` and any missing parents.
pub fn create_dir_all(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}

/// Removes the file at `path`.
pub fn remove_file(path: &Path) -> std::io::Result<()> {
    std::fs::remove_file(path)
}

/// An open file handle: sequential reads and absolute seeks.
#[derive(Debug)]
pub struct File {
    inner: std::fs::File,
}

impl File {
    /// Reads exactly `buf.len()` bytes, or fails with the underlying
    /// I/O error.
    pub fn read_exact(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.inner.read_exact(buf)
    }

    /// Seeks to an absolute byte offset relative to the start of the
    /// file. Returns the new absolute position.
    pub fn seek(&mut self, offset: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(offset)
    }

    /// The length of the file, in bytes, or an I/O error when the
    /// metadata cannot be read.
    pub fn len(&self) -> std::io::Result<u64> {
        Ok(self.inner.metadata()?.len())
    }

    /// Whether the file is a regular file.
    pub fn is_file(&self) -> std::io::Result<bool> {
        Ok(self.inner.metadata()?.is_file())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn write_open_len_and_remove_round_trip() {
        let path = std::env::temp_dir().join(format!(
            "nova-core-fs-roundtrip-{}-{}",
            std::process::id(),
            line!()
        ));
        crate::fs::write(&path, b"nova").expect("write");
        let file = crate::fs::open(&path).expect("open");
        assert_eq!(file.len().expect("metadata length"), 4);
        drop(file);
        crate::fs::remove_file(&path).expect("remove");
        assert!(!path.exists());
    }
}
