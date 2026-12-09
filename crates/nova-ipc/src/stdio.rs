//! The duplex server: NDJSON in, NDJSON out.
//!
//! A connection is a sequence of LF-terminated JSON documents
//! (`NOVA_AGENT_INTERFACE_SPEC.md` §2.2). The server reads a line, frames
//! it, dispatches against the interface, writes the response, and stops at
//! end of input. Every response is exactly one line.
//!
//! # The in-memory duplex
//!
//! [`MemoryPipe`] is the test-side pipe: a pair of byte buffers that
//! behaves like a duplex stream. No process is spawned, no socket is
//! opened, and no filesystem is touched. [`JsonRpcServer`] is generic over
//! any `R: std::io::Read` and `W: std::io::Write`, so a real stdio adapter
//! is a one-line construction — but wiring one is out of scope for this
//! crate (W8 ships the framing and the dispatcher, not a daemon).
//!
//! # Failure discipline
//!
//! A line longer than the published byte limit is answered with the
//! registered `NOVA0109` and the connection continues; a frame that cannot
//! be decoded is answered with its registered code and the connection
//! continues; a frame whose id has already been used is answered with
//! `NOVA0106` and the connection continues. The connection is never
//! torn down by a client error, and the server never panics.

use std::io::{BufRead, Read, Write};

use nova_agent_interface::{Executor, LocalNovaAgentInterface};
use nova_canonical::to_canonical_string;

use crate::frame::{parse_request_frame, err_response};
use nova_agent_interface::InterfaceFailure;
use nova_capabilities::constraints::MAX_REQUEST_BYTES;
use crate::methods::{CONNECTION_MARKER, Connection};

/// One message allowed on the wire: a line of LF-terminated JSON.
pub type JsonRpcServer<R, W> = StdIo<R, W>;

/// A duplex in-memory pipe for tests.
///
/// Cloning the pipe yields the other end of the same stream: give one
/// clone to [`StdIo`] as the reader and one as the writer. No process is
/// spawned and no byte touches the filesystem.
#[derive(Debug, Clone)]
pub struct MemoryPipe {
    inner: std::rc::Rc<std::cell::RefCell<PipeInner>>,
}

impl Default for MemoryPipe {
    fn default() -> MemoryPipe {
        MemoryPipe::new(Vec::new())
    }
}

/// The shared state of the two pipe ends.
#[derive(Debug)]
struct PipeInner {
    /// Bytes the server will read.
    input: Vec<u8>,
    /// Bytes the server wrote.
    output: Vec<u8>,
    /// How far into `input` the reader has consumed.
    cursor: usize,
}

impl MemoryPipe {
    /// A pipe seeded with the bytes of the requests to serve.
    pub fn new(input: Vec<u8>) -> MemoryPipe {
        MemoryPipe {
            inner: std::rc::Rc::new(std::cell::RefCell::new(PipeInner {
                input,
                output: Vec::new(),
                cursor: 0,
            })),
        }
    }

    /// The bytes the server wrote.
    pub fn output(&self) -> Vec<u8> {
        self.inner.borrow().output.clone()
    }
}

impl Read for MemoryPipe {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let mut inner = self.inner.borrow_mut();
        let remaining = inner.input.len().saturating_sub(inner.cursor);
        let take = remaining.min(buffer.len());
        buffer[..take].copy_from_slice(&inner.input[inner.cursor..inner.cursor + take]);
        inner.cursor += take;
        Ok(take)
    }
}

impl Write for MemoryPipe {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.inner.borrow_mut().output.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The server itself: a reader, a writer, the interface, and the
/// per-connection state.
#[derive(Debug)]
pub struct StdIo<R, W> {
    reader: R,
    writer: W,
    interface: LocalNovaAgentInterface,
    connection: Connection,
}

impl<R, W> StdIo<R, W>
where
    R: Read,
    W: Write,
{
    /// A server with no executor installed.
    pub fn new(reader: R, writer: W) -> StdIo<R, W> {
        StdIo {
            reader,
            writer,
            interface: LocalNovaAgentInterface::new(),
            connection: Connection::new(),
        }
    }

    /// Installs the executor used by `nova.result`.
    pub fn with_executor(self, executor: impl Executor + 'static) -> StdIo<R, W> {
        self.interface.set_executor(executor);
        self
    }

    /// Serves the connection to end of input.
    ///
    /// Returns the number of messages answered. Reading stops at the end
    /// of input or at a hard I/O error; messages that are individually
    /// undecodable are answered in band and the loop continues.
    pub fn serve(&mut self) -> std::io::Result<usize> {
        let mut reader = std::io::BufReader::new(&mut self.reader);
        let mut answered = 0usize;

        loop {
            // Read one LF-terminated line, bounded by the published byte
            // ceiling: an arbitrarily long line is refused, never
            // accumulated, never stored.
            let mut line = Vec::new();
            let n = Read::by_ref(&mut reader)
                .take((MAX_REQUEST_BYTES + 1) as u64)
                .read_until(b'\n', &mut line)?;
            if n == 0 {
                // End of input.
                return Ok(answered);
            }
            if line.len() > MAX_REQUEST_BYTES {
                // Discard the rest of the line without storing it.
                let mut discard = Vec::new();
                let _ = reader.read_until(b'\n', &mut discard);
                let response = err_response(
                    None,
                    InterfaceFailure::one(
                        "NOVA0109",
                        format!(
                            "the frame exceeds the maximum accepted size of {MAX_REQUEST_BYTES} bytes"
                        ),
                    )
                    .error_document(CONNECTION_MARKER),
                );
                let mut out = to_canonical_string(&response).into_bytes();
                out.push(b'\n');
                self.writer.write_all(&out)?;
                answered += 1;
                continue;
            }
            // Strip one trailing LF (and a CRLF if a client emitted one).
            if line.ends_with(b"\n") {
                line.pop();
                if line.ends_with(b"\r") {
                    line.pop();
                }
            }

            let response = Self::answer_line(&self.interface, &mut self.connection, &line);
            let mut out = to_canonical_string(&response).into_bytes();
            out.push(b'\n');
            self.writer.write_all(&out)?;
            answered += 1;
        }
    }

    /// Answers one line, however it looks.
    ///
    /// The interface and the connection are passed explicitly so the I/O
    /// halves of `self` stay usable for the caller's lifetime.
    fn answer_line(
        interface: &LocalNovaAgentInterface,
        connection: &mut Connection,
        line: &[u8],
    ) -> nova_canonical::Value {
        match parse_request_frame(line) {
            Ok(frame) => {
                if let Err(diagnostic) = connection.admit(&frame) {
                    return crate::frame::err_response(
                        Some(&frame.id),
                        nova_agent_interface::InterfaceFailure {
                            diagnostics: vec![diagnostic],
                        }
                        .error_document(CONNECTION_MARKER),
                    );
                }
                connection.dispatch(interface, frame)
            }
            Err(diagnostics) => {
                let diagnostics = diagnostics;
                crate::frame::err_response(
                    None,
                    nova_agent_interface::InterfaceFailure { diagnostics }
                        .error_document(CONNECTION_MARKER),
                )
            }
        }
    }
}
