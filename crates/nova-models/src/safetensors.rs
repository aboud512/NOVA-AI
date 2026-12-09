//! A small, streaming safetensors reader — the format is a length-prefixed JSON header (8-byte little-endian length, then UTF-8 JSON), followed by raw tensor payloads. No external crate; the header is parsed with `nova-canonical` and every constraint is checked before any payload byte is read beyond what the caller asks for.
//!
//! Safety rules (per the format's reader obligations):
//!
//! * offsets and sizes are bounded by the file length with checked arithmetic — no wrapping;
//! * dtype names are mapped to the spec-supported element ids — anything else is refused here;
//! * every tensor's declared `dtype × shape` must equal its declared payload length;
//! * tensors must not overlap (offsets strictly increasing after sorting by offset);
//! * `__metadata__` is accepted and its value is ignored (format metadata is not model state);
//! * `SafetensorsConfig` caps file size (default 8 GiB), header length, and tensor count.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::json_lite::{self, Json};
use crate::FormatError;

/// One tensor described by the safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// The tensor name, e.g. `model.layers.0.self_attn.q_proj.weight`.
    pub name: String,
    /// The dtype name verbatim (`F16`, `F32`, `BF16`, `I8`, `U8`, `I32`).
    pub dtype: String,
    /// The dimensions, row-major order.
    pub shape: Vec<u64>,
    /// The absolute file offset pair `[begin, end)` of the payload (absolute within the file).
    pub data_offsets: (u64, u64),
}

/// Reader limits for a safetensors file. Not format constants — caps owned by this reader.
#[derive(Debug, Clone, Copy)]
pub struct SafetensorsConfig {
    /// Refuse files larger than this (default 8 GiB).
    pub max_file_bytes: u64,
    /// Refuse files whose JSON header exceeds this (default 1 MiB).
    pub max_header_bytes: u64,
    /// Refuse files with more tensor entries than this (default 1024).
    pub max_tensors: u32,
}

impl Default for SafetensorsConfig {
    fn default() -> Self {
        Self {
            max_file_bytes: 8 * 1024 * 1024 * 1024,
            max_header_bytes: 1024 * 1024,
            max_tensors: 1024,
        }
    }
}

/// A parsed safetensors header plus a handle to the source file.
#[derive(Debug)]
pub struct Safetensors {
    /// The tensors in the order they appear in the file's JSON object.
    pub entries: Vec<TensorMeta>,
    file: fs::File,
    /// Byte position of the first payload byte (after the 8-byte length prefix and the JSON header).
    ///
    /// Absolute offsets in [`TensorMeta::data_offsets`] already include this base.
    payload_offset: u64,
}

impl Safetensors {
    /// Open and validate a safetensors file without reading payload bytes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::open_with_config(path, &SafetensorsConfig::default())
    }

    /// Open and validate a safetensors file against explicit limits.
    pub fn open_with_config(path: impl AsRef<Path>, config: &SafetensorsConfig) -> Result<Self, FormatError> {
        let path = path.as_ref();
        let metadata = fs::metadata(path).map_err(|e| {
            FormatError::new(
                "NOVA8003",
                format!("safetensors file cannot be opened ({}): {e}", path.display()),
            )
        })?;
        if metadata.len() > config.max_file_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!(
                    "safetensors file is {} bytes; the reader maximum is {}",
                    metadata.len(),
                    config.max_file_bytes
                ),
            ));
        }
        if metadata.len() < 8 {
            return Err(FormatError::new("NOVA8003", "file is shorter than the 8-byte length prefix"));
        }
        let mut file = fs::File::open(path).map_err(|e| {
            FormatError::new(
                "NOVA8003",
                format!("safetensors file cannot be opened ({}): {e}", path.display()),
            )
        })?;

        let mut len_buf = [0u8; 8];
        file
            .read_exact(&mut len_buf)
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot read the length prefix: {e}")))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > config.max_header_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!(
                    "safetensors header declares {header_len} bytes; the reader maximum is {}",
                    config.max_header_bytes
                ),
            ));
        }
        let header_start = 8u64;
        let declared_header_end = header_start
            .checked_add(header_len)
            .ok_or_else(|| FormatError::new("NOVA8005", "the declared header length overflows u64"))?;
        if declared_header_end > metadata.len() {
            return Err(FormatError::new(
                "NOVA8003",
                format!(
                    "declared header end {declared_header_end} exceeds the file size {}",
                    metadata.len()
                ),
            ));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file
            .seek(SeekFrom::Start(header_start))
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot seek the header: {e}")))?;
        file
            .read_exact(&mut header_bytes)
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot read the header: {e}")))?;
        let header = std::str::from_utf8(&header_bytes)
            .map_err(|_| FormatError::new("NOVA8005", "safetensors header is not valid UTF-8"))?;
        let value = json_lite::parse(header)
            .map_err(|e| FormatError::new("NOVA8005", format!("safetensors header is not valid JSON ({e})")))?;
        let members = match &value {
            Json::Object(members) => members,
            _ => return Err(FormatError::new("NOVA8005", "safetensors header is not a JSON object")),
        };

        let payload_offset = declared_header_end;
        let mut entries = Vec::new();
        for (key, value) in members {
            if key == "__metadata__" {
                continue;
            }
            let obj = match value {
                Json::Object(_) => value,
                _ => {
                    return Err(FormatError::new(
                        "NOVA8005",
                        format!("tensor {key}'s descriptor is not an object"),
                    ))
                }
            };
            let dtype = string_field(obj, "dtype", key)?;
            let shape = array_u64_field(obj, "shape", key)?;
            let offsets = array_u64_field(obj, "data_offsets", key)?;
            if offsets.len() != 2 {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {key}'s data_offsets must hold exactly two elements"),
                ));
            }
            if shape.is_empty() {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {key} declares an empty rank"),
                ));
            }
            let dtype_id = dtype_id(&dtype).ok_or_else(|| {
                FormatError::new("NOVA8002", format!("tensor {key} declares unsupported dtype `{dtype}`"))
            })?;
            let elements = shape_size(&shape)?;
            let bytes = elements
                .checked_mul(dtype_width(dtype_id))
                .ok_or_else(|| FormatError::new("NOVA8006", format!("tensor {key}'s element count overflows")))?;
            let (begin, end) = (offsets[0], offsets[1]);
            if end < begin {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {key}'s data_offsets are inverted"),
                ));
            }
            let span = end - begin;
            if span != bytes {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {key}'s payload is {span} bytes; its dtype and shape require {bytes}"),
                ));
            }
            entries.push(TensorMeta {
                name: key.clone(),
                dtype,
                shape,
                data_offsets: (
                    payload_offset
                        .checked_add(begin)
                        .ok_or_else(|| FormatError::new("NOVA8006", "a tensor offset overflows u64"))?,
                    payload_offset
                        .checked_add(end)
                        .ok_or_else(|| FormatError::new("NOVA8006", "a tensor offset overflows u64"))?,
                ),
            });
        }
        if entries.len() > config.max_tensors as usize {
            return Err(FormatError::new(
                "NOVA8005",
                format!("safetensors file carries {} tensors; the reader maximum is {}", entries.len(), config.max_tensors),
            ));
        }
        for entry in &entries {
            if entry.data_offsets.1 > metadata.len() {
                return Err(FormatError::new(
                    "NOVA8003",
                    format!("tensor `{}` ends beyond the file size", entry.name),
                ));
            }
        }
        // Disjoint payloads, byte-exact.
        let mut sorted = entries.clone();
        sorted.sort_by_key(|t| t.data_offsets.0);
        for window in sorted.windows(2) {
            if window[0].data_offsets.1 > window[1].data_offsets.0 {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!(
                        "tensor `{}` overlaps tensor `{}`",
                        window[0].name, window[1].name
                    ),
                ));
            }
        }
        Ok(Self { entries, file, payload_offset })
    }

    /// The absolute offset of the first payload byte in the file.
    pub fn payload_offset(&self) -> u64 {
        self.payload_offset
    }

    /// Read one tensor's payload bytes.
    pub fn read_tensor(&self, index: usize) -> Result<Vec<u8>, FormatError> {
        let entry = self.entries.get(index).ok_or_else(|| {
            FormatError::new("NOVA8003", format!("tensor index {index} is out of range"))
        })?;
        let len = (entry.data_offsets.1 - entry.data_offsets.0) as usize;
        let mut bytes = vec![0u8; len];
        let mut file = self.file.try_clone().map_err(|e| {
            FormatError::new("NOVA8003", format!("cannot clone the file handle: {e}"))
        })?;
        file
            .seek(SeekFrom::Start(entry.data_offsets.0))
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot seek the payload: {e}")))?;
        file
            .read_exact(&mut bytes)
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot read the payload: {e}")))?;
        Ok(bytes)
    }
}

fn string_field(object: &Json, field: &str, tensor: &str) -> Result<String, FormatError> {
    match object.get(field) {
        Some(Json::Str(text)) => Ok(text.clone()),
        Some(_) => Err(FormatError::new(
            "NOVA8005",
            format!("tensor {tensor}'s `{field}` is not a string"),
        )),
        None => Err(FormatError::new(
            "NOVA8005",
            format!("tensor {tensor} is missing `{field}`"),
        )),
    }
}

fn array_u64_field(object: &Json, field: &str, tensor: &str) -> Result<Vec<u64>, FormatError> {
    let value = object.get(field).ok_or_else(|| {
        FormatError::new(
            "NOVA8005",
            format!("tensor {tensor} is missing `{field}`"),
        )
    })?;
    let items = match value {
        Json::Array(items) => items,
        _ => {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor {tensor}'s `{field}` is not an array"),
            ))
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item.as_uint() {
            Some(value) => out.push(value),
            None => {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {tensor}'s `{field}` holds a non-integer"),
                ))
            }
        }
    }
    Ok(out)
}

fn shape_size(shape: &[u64]) -> Result<u64, FormatError> {
    let mut acc: u64 = 1;
    for &d in shape {
        acc = acc.checked_mul(d).ok_or_else(|| FormatError::new("NOVA8006", "the tensor element count overflows"))?;
    }
    Ok(acc)
}

fn dtype_id(name: &str) -> Option<u16> {
    match name {
        "F32" => Some(1),
        "F16" => Some(2),
        "BF16" => Some(3),
        "I8" => Some(4),
        "U8" => Some(5),
        "I32" => Some(6),
        "F64" => Some(7),
        _ => None,
    }
}

fn dtype_width(id: u16) -> u64 {
    match id {
        1 => 4, // F32
        2 | 3 => 2, // F16 / BF16
        4 | 5 => 1, // I8 / U8
        6 => 4, // I32
        7 => 8, // F64
        _ => 4, // unreachable — the dtype table above whitelists exactly these
    }
}
