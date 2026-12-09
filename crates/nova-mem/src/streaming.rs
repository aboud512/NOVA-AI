//! Streaming tensor payload reader — bounded, chunked, CRC-verified.
//!
//! Phase B, unit B-2 of the NOVA-AI expansion. Reads a single tensor payload
//! from an open file handle in fixed-size chunks, computing CRC-32C
//! incrementally, without retaining the full payload in memory.
//!
//! # Design
//!
//! * **Bounded memory:** a single fixed-size chunk buffer (64 KiB by default),
//!   constant regardless of tensor size. No `Vec` the size of the tensor is
//!   ever allocated as a temporary.
//! * **Incremental CRC:** each chunk is fed to [`nova_ir::crc32c::Crc32cHasher`]
//!   as it is read; the final CRC is compared against the declared checksum
//!   only after every byte has been consumed.
//! * **Early failure:** a truncated payload (premature EOF) or a CRC mismatch
//!   is reported as soon as it is detectable; no partial resident state leaks.

use std::io::{self, Read, Seek, SeekFrom};

use nova_ir::crc32c::Crc32cHasher;

/// Size of each streaming chunk (64 KiB). Constant, bounded memory
/// regardless of tensor size. Documented here so callers can size their
/// budgets accordingly.
pub const STREAM_CHUNK_SIZE: usize = 64 * 1024;

/// Reads one tensor payload from an open reader in bounded chunks, verifying
/// CRC-32C incrementally.
///
/// The caller supplies the reader (already positioned elsewhere if needed),
/// the absolute payload `offset`, the declared `size` in bytes, and the
/// declared `expected_crc`. Each call to [`next_chunk`](Self::next_chunk)
/// returns the next chunk of payload bytes; the caller processes them and
/// calls [`next_chunk`](Self::next_chunk) again until it returns `None`.
/// Finally [`verify`](Self::verify) confirms the CRC matches and all expected
/// bytes were read.
///
/// # Errors
///
/// * `UnexpectedEof` — the reader ends before `size` bytes have been read
///   (truncated payload).
/// * `InvalidData` — the computed CRC-32C does not match `expected_crc`
///   (payload corruption).
/// * Other [`std::io::Error`] kinds — underlying read/seek failures.

pub struct StreamingTensorReader<'a, R: Read + Seek + 'a> {
    reader: &'a mut R,
    hasher: Crc32cHasher,
    chunk: Vec<u8>,
    remaining: u64,
    expected_crc: u32,
}

impl<'a, R: Read + Seek + 'a> StreamingTensorReader<'a, R> {
    /// Open a streaming reader for the payload at `offset` with `size` bytes
    /// and declared CRC `expected_crc`. Seeks the reader to `offset` first.
    pub fn new(
        reader: &'a mut R,
        offset: u64,
        size: u64,
        expected_crc: u32,
    ) -> io::Result<Self> {
        reader.seek(SeekFrom::Start(offset))?;
        Ok(Self {
            reader,
            hasher: Crc32cHasher::new(),
            chunk: vec![0u8; STREAM_CHUNK_SIZE],
            remaining: size,
            expected_crc,
        })
    }

    /// Read the next chunk of payload bytes.
    ///
    /// Returns `Ok(Some(chunk))` with `0 < chunk.len() <= STREAM_CHUNK_SIZE`,
    /// `Ok(None)` when all expected bytes have been read, or `Err` on I/O
    /// error or premature EOF. The returned slice borrows the internal chunk
    /// buffer and is valid until the next call.
    pub fn next_chunk(&mut self) -> io::Result<Option<&[u8]>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let want = self.remaining.min(self.chunk.len() as u64) as usize;
        let n = self.reader.read(&mut self.chunk[..want])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "premature EOF: wanted {} more bytes of payload, got 0",
                    self.remaining
                ),
            ));
        }
        self.hasher.update(&self.chunk[..n]);
        self.remaining -= n as u64;
        Ok(Some(&self.chunk[..n]))
    }

    /// Verify that all expected bytes were read and the CRC matches.
    ///
    /// Must be called after [`next_chunk`](Self::next_chunk) returns `None`.
    /// Consumes the reader.
    pub fn verify(self) -> io::Result<()> {
        if self.remaining != 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "incomplete payload: {} bytes still unread",
                    self.remaining
                ),
            ));
        }
        let computed = self.hasher.finish();
        if computed != self.expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "payload CRC mismatch (declared {:#010x}, computed {:#010x})",
                    self.expected_crc, computed
                ),
            ));
        }
        Ok(())
    }

    /// Bytes still unread.
    pub fn remaining(&self) -> u64 {
        self.remaining
    }
}
