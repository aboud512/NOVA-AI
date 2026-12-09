//! The container formats the system reads and writes.
//!
//! The catalogue is the set of formats `AGENT_CAPABILITY_DISCOVERY_SPEC.md`
//! §3.6 publishes. Each entry names the container's extension, its magic
//! bytes and its version.
//!
//! # `.nir` is never writable
//!
//! The IR container is compiler output. An agent may read an IR module; it
//! may never author one (ADR-0013). The `writable` flag is therefore
//! `false` for `.nir` and `true` for the rest, and the flag is what a client
//! checks before attempting to emit a container.
//!
//! # The magic bytes
//!
//! The magic is published in the specification with its escape sequences
//! written out — `NIR\x01` — and the escape sequence is part of the magic:
//! the version discriminator byte follows the three-letter mnemonic. The
//! entries below carry the mnemonic and the discriminator separately, so the
//! bytes are unambiguous and cannot be confused with the literal text
//! `NIR\x01`.

/// A container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    /// The kind of artefact the format carries.
    pub kind: &'static str,
    /// The file extension, including the dot.
    pub extension: &'static str,
    /// The three-letter mnemonic.
    pub magic: &'static str,
    /// The container version discriminator byte.
    pub version_byte: u8,
    /// The format version.
    pub version: &'static str,
    /// Whether the system can read the format.
    pub readable: bool,
    /// Whether the system can write the format.
    pub writable: bool,
}

impl Format {
    /// The magic as a byte string, mnemonic followed by the discriminator.
    ///
    /// This is the byte sequence the container starts with.
    pub fn magic_bytes(&self) -> Vec<u8> {
        let mut bytes = self.magic.as_bytes().to_vec();
        bytes.push(self.version_byte);
        bytes
    }

    /// The magic as the escaped text the specification publishes.
    ///
    /// `NVM\x01` — the escape sequence, not the literal characters.
    pub fn magic_escaped(&self) -> String {
        format!("{}\\x{:02x}", self.magic, self.version_byte)
    }
}

/// Every published format, in catalogue order.
pub const FORMATS: &[Format] = &[
    Format {
        kind: "model",
        extension: ".nvm",
        magic: "NVM",
        version_byte: 0x01,
        version: "1.0",
        readable: true,
        writable: true,
    },
    Format {
        kind: "tokenizer",
        extension: ".nvt",
        magic: "NVT",
        version_byte: 0x01,
        version: "1.0",
        readable: true,
        writable: true,
    },
    Format {
        kind: "dataset",
        extension: ".nvd",
        magic: "NVD",
        version_byte: 0x01,
        version: "1.0",
        readable: true,
        writable: true,
    },
    Format {
        kind: "checkpoint",
        extension: ".nvc",
        magic: "NVC",
        version_byte: 0x01,
        version: "1.0",
        readable: true,
        writable: true,
    },
    Format {
        kind: "ir",
        extension: ".nir",
        magic: "NIR",
        version_byte: 0x01,
        version: "1.0",
        readable: true,
        // The IR container is compiler output. Agents read it; they never
        // author it (ADR-0013).
        writable: false,
    },
];

/// The format with the given extension, if it is published.
pub fn by_extension(extension: &str) -> Option<&'static Format> {
    FORMATS
        .iter()
        .find(|format| format.extension == extension)
}
