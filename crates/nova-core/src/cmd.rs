//! Subprocess output capture (`std::process::Command`).
//!
//! The whole surface is one function: run a program, return its stdout,
//! or `None` when it cannot be run, exits non-zero, or produces no
//! output. No PATH policy, no environment construction, no shell — the
//! caller names the program and its arguments directly.
//!
//! Nothing here spawns a daemon, opens a socket or touches the network;
//! it exists for the few build-time queries the harness performs
//! (`rustc --version`, `cargo --version`, `git rev-parse HEAD`).

/// Runs `command` with its arguments and returns the trimmed stdout, or
/// `None` when the program cannot be spawned, exits non-zero, or writes
/// nothing to stdout.
pub fn output(command: &[&str]) -> Option<String> {
    let output = std::process::Command::new(command[0])
        .args(&command[1..])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_owned())
    }
}
