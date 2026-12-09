//! The canonical writer.
//!
//! This is where the canonical form is actually produced. Everything here is
//! fixed by ADR-0024 and by `STRUCTURED_REQUEST_SCHEMA.md` §7:
//!
//! * **Object keys** are written in ascending byte order of their UTF-8
//!   encoding. The order comes from the `BTreeMap` in [`crate::value::Object`],
//!   not from insertion order and not from a hash iteration order.
//! * **Strings** use one fixed escaping policy, stated below.
//! * **Numbers** use one fixed textual form: integers as decimal digits,
//!   floats in the shortest form that round-trips.
//! * **Whitespace** is minimal. The canonical form is compact; a pretty
//!   rendering is a separate, explicitly requested projection and is not the
//!   canonical form.
//! * **Line endings** are LF only. There is no byte-order mark.
//!
//! Nothing here reads a clock, a random source, an environment variable or a
//! pointer address, so the same value always produces the same bytes.

use crate::value::Value;

/// The canonical rendering options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    /// Whether to indent the output.
    ///
    /// The canonical form is **compact**: `false`. An indented rendering is a
    /// human-facing projection of the same value, requested explicitly, and
    /// is *not* the canonical form — ADR-0024 §2.3 keeps the canonical
    /// serialisation and the human rendering distinct.
    pub pretty: bool,
}

impl Format {
    /// The compact canonical form: no insignificant whitespace.
    pub const CANONICAL: Format = Format { pretty: false };

    /// An indented rendering of the same value.
    ///
    /// Provided for human review. It carries the same key order and the same
    /// escaping policy as the canonical form, so it remains deterministic and
    /// diff-friendly.
    pub const PRETTY: Format = Format { pretty: true };
}

impl Default for Format {
    fn default() -> Self {
        Format::CANONICAL
    }
}

/// Renders a value in the compact canonical form.
///
/// The result is the canonical serialisation of the value: identical logical
/// content always yields identical bytes.
pub fn to_canonical_string(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out, Format::CANONICAL, 0);
    out
}

/// Renders a value in the requested format.
///
/// With [`Format::CANONICAL`] this is exactly [`to_canonical_string`].
pub fn to_string_with(value: &Value, format: Format) -> String {
    let mut out = String::new();
    write_value(value, &mut out, format, 0);
    out
}

/// Renders a value in the compact canonical form, as bytes.
pub fn to_canonical_bytes(value: &Value) -> Vec<u8> {
    to_canonical_string(value).into_bytes()
}

fn write_value(value: &Value, out: &mut String, format: Format, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Float(f) => write_float(*f, out),
        Value::Str(s) => write_string(s, out),
        Value::Array(items) => write_array(items, out, format, depth),
        Value::Object(object) => write_object(object, out, format, depth),
    }
}

/// Writes a float in its shortest round-tripping form.
///
/// `{:?}` on `f64` is Rust's shortest representation that parses back to the
/// same value, and it always contains a `.` or an exponent, so a float is
/// never confused with an integer. `Display` is deliberately *not* used: it
/// prints `100.0f64` as `100`, which would make a float indistinguishable
/// from an integer and would break the round-trip property.
///
/// A non-finite float has no JSON representation. Such a value cannot have
/// been produced by the parser, and writing it would produce a document that
/// no JSON reader accepts; it is written as `null` rather than as a token no
/// reader understands.
fn write_float(value: f64, out: &mut String) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    out.push_str(&format!("{:?}", value));
}

/// Writes a string using the fixed escaping policy.
///
/// The policy is:
///
/// * `"` and `\` are escaped with a backslash;
/// * the control characters U+0008, U+0009, U+000A, U+000C and U+000D use
///   the short forms `\b`, `\t`, `\n`, `\f` and `\r`;
/// * every other character below U+0020 is written as `\u00xx` with lowercase
///   hexadecimal digits;
/// * every other character, including all non-ASCII text, is written as
///   itself in UTF-8.
///
/// The policy is total, deterministic, and independent of locale: the same
/// string always produces the same bytes.
fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{09}' => out.push_str("\\t"),
            '\u{0a}' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\u{0d}' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_array(items: &[Value], out: &mut String, format: Format, depth: usize) {
    if items.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push('[');
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_separator(out, format, depth + 1);
        write_value(item, out, format, depth + 1);
    }
    write_separator(out, format, depth);
    out.push(']');
}

fn write_object(
    object: &crate::value::Object,
    out: &mut String,
    format: Format,
    depth: usize,
) {
    if object.is_empty() {
        out.push_str("{}");
        return;
    }
    out.push('{');
    for (index, (key, value)) in object.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_separator(out, format, depth + 1);
        write_string(key, out);
        out.push(':');
        if format.pretty {
            out.push(' ');
        }
        write_value(value, out, format, depth + 1);
    }
    write_separator(out, format, depth);
    out.push('}');
}

/// Writes the whitespace that separates two members or elements.
///
/// The compact form writes nothing. The indented form writes a newline and the
/// indentation — LF only, never CR.
fn write_separator(out: &mut String, format: Format, depth: usize) {
    if !format.pretty {
        return;
    }
    out.push('\n');
    for _ in 0..depth {
        out.push_str("  ");
    }
}
