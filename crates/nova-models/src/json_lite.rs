//! A minimal JSON reader/writer for machine-generated JSON documents — the two
//! files this module serves are the safetensors header (JSON) and the model's
//! `config.json`. Deliberately strict and small:
//!
//! * objects (key order preserved, duplicate keys refused), arrays, strings,
//!   integers (`i64`/`u64`), floats (`f64`), booleans and `null`;
//! * strings carry the full escape set including `\uXXXX` with UTF-16 surrogate
//!   pairs; raw non-ASCII UTF-8 is passed through unchanged (the input is
//!   already valid UTF-8 — it arrives as `&str`);
//! * numbers with a fraction or exponent part are floats (`str::parse::<f64>`,
//!   correctly rounded); integers are exact to `u64`;
//! * nesting depth is limited (32); anything outside this subset is refused
//!   with a position-annotated error — silently misreading a file is worse
//!   than refusing it.
//!
//! The writer escapes on emission and keeps insertion order. It exists so this
//! crate can build the META document without taking a dependency on
//! `nova-canonical` (the crate boundary pins `nova-ir` as the only
//! dependency).

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    /// `null`.
    Null,
    /// `true` / `false`.
    Bool(bool),
    /// A negative or signed integer that fits an `i64`.
    Int(i64),
    /// A non-negative integer that fits a `u64` (covers `i64`-range values too via `Int`).
    Uint(u64),
    /// A number with a fraction or exponent part.
    Float(f64),
    /// A string (already unescaped).
    Str(String),
    /// An array.
    Array(Vec<Json>),
    /// An object — members in source order; keys are unique (duplicates are refused at parse time).
    Object(Vec<(String, Json)>),
}

impl Json {
    /// The member with the given key, if this value is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    /// `Some(text)` when this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(text) => Some(text),
            _ => None,
        }
    }

    /// `Some(value)` when this value is an integer of any range.
    pub fn as_uint(&self) -> Option<u64> {
        match self {
            Json::Int(value) => u64::try_from(*value).ok(),
            Json::Uint(value) => Some(*value),
            Json::Float(value) if value.fract() == 0.0 && *value >= 0.0 && *value <= 2f64.powi(64) => {
                Some(*value as u64)
            }
            _ => None,
        }
    }

    /// `Some(value)` when this value is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// `Some(value)` when this value is a float or an integer (integers are widened).
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Json::Int(value) => Some(*value as f64),
            Json::Uint(value) => Some(*value as f64),
            Json::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// `Some(items)` when this value is an array.
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    /// `Some(members)` when this value is an object.
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(members) => Some(members),
            _ => None,
        }
    }
}

/// Maximum object nesting depth.
const MAX_DEPTH: usize = 32;

/// Parse a JSON document.
pub fn parse(input: &str) -> Result<Json, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        position: 0,
        depth: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.position != parser.bytes.len() {
        return Err(format!("trailing data at byte {}", parser.position));
    }
    Ok(value)
}

/// Serialise a JSON value with deterministic insertion order and full string escaping.
pub fn to_string(value: &Json) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => out.push_str(&i.to_string()),
        Json::Uint(u) => out.push_str(&u.to_string()),
        Json::Float(f) => {
            let text = f.to_string();
            out.push_str(&text);
        }
        Json::Str(text) => write_escaped(text, out),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Json::Object(members) => {
            out.push('{');
            for (index, (key, value)) in members.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_escaped(key, out);
                out.push(':');
                write_value(value, out);
            }
            out.push('}');
        }
    }
}

fn write_escaped(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_whitespace(&mut self) {
        while let Some(&byte) = self.bytes.get(self.position) {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.bytes.get(self.position) == Some(&byte) {
            self.position += 1;
            Ok(())
        } else {
            Err(format!("expected `{}` at byte {}", byte as char, self.position))
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        if self.depth >= MAX_DEPTH {
            return Err(format!("nesting exceeds the maximum of {MAX_DEPTH} at byte {}", self.position));
        }
        match self.bytes.get(self.position) {
            Some(b'{') => {
                self.depth += 1;
                let result = self.parse_object();
                self.depth -= 1;
                result
            }
            Some(b'[') => {
                self.depth += 1;
                let result = self.parse_array();
                self.depth -= 1;
                result
            }
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", Json::Bool(true)),
            Some(b'f') => self.parse_literal("false", Json::Bool(false)),
            Some(b'n') => self.parse_literal("null", Json::Null),
            Some(&b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(format!("unexpected byte at position {}", self.position)),
            None => Err("unexpected end of input".to_string()),
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut members = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.position) == Some(&b'}') {
            self.position += 1;
            return Ok(Json::Object(members));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            if members.iter().any(|(name, _): &(String, Json)| *name == key) {
                return Err(format!("duplicate member `{key}` at byte {}", self.position));
            }
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            let value = self.parse_value()?;
            members.push((key, value));
            self.skip_whitespace();
            match self.bytes.get(self.position) {
                Some(b',') => {
                    self.position += 1;
                }
                Some(b'}') => {
                    self.position += 1;
                    return Ok(Json::Object(members));
                }
                _ => return Err(format!("expected `,` or `}}` at byte {}", self.position)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.position) == Some(&b']') {
            self.position += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_whitespace();
            let value = self.parse_value()?;
            items.push(value);
            self.skip_whitespace();
            match self.bytes.get(self.position) {
                Some(b',') => {
                    self.position += 1;
                }
                Some(b']') => {
                    self.position += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(format!("expected `,` or `]` at byte {}", self.position)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let byte = *self.bytes.get(self.position).ok_or_else(|| "unterminated string".to_string())?;
            self.position += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = *self.bytes.get(self.position).ok_or_else(|| "unterminated escape".to_string())?;
                    self.position += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex_escape()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate — must be followed by \\uXXXX low surrogate.
                                if self.bytes.get(self.position) == Some(&b'\\') {
                                    self.position += 1;
                                    self.expect(b'u')?;
                                    let low = self.parse_hex_escape()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err("a lone high surrogate is not valid JSON".to_string());
                                    }
                                    let combined = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                    out.push(char::from_u32(combined).ok_or_else(|| "invalid surrogate pair".to_string())?);
                                } else {
                                    return Err("a lone high surrogate is not valid JSON".to_string());
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("a lone low surrogate is not valid JSON".to_string());
                            } else {
                                out.push(char::from_u32(code).ok_or_else(|| "invalid \\u escape".to_string())?);
                            }
                        }
                        _ => return Err(format!("invalid escape `\\{}` at byte {}", escape as char, self.position)),
                    }
                }
                0x00..=0x1f => return Err("raw control character in string".to_string()),
                _ => {
                    // Copy the UTF-8 sequence through; `input` is already a valid &str.
                    if byte < 0x80 {
                        out.push(byte as char);
                    } else {
                        let start = self.position - 1;
                        let width = utf8_width(byte).ok_or_else(|| "invalid UTF-8 in string".to_string())?;
                        // The input is a &str, so this slice is always valid UTF-8.
                        self.position = start + width;
                        out.push_str(std::str::from_utf8(&self.bytes[start..start + width]).map_err(|_| "invalid UTF-8 in string".to_string())?);
                    }
                }
            }
        }
    }

    fn parse_hex_escape(&mut self) -> Result<u32, String> {
        let mut code: u32 = 0;
        for _ in 0..4 {
            let byte = *self.bytes.get(self.position).ok_or_else(|| "truncated \\u escape".to_string())?;
            self.position += 1;
            let digit = (byte as char).to_digit(16).ok_or_else(|| "invalid hex digit in \\u escape".to_string())?;
            code = (code << 4) | digit;
        }
        Ok(code)
    }

    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.position..].starts_with(literal.as_bytes()) {
            self.position += literal.len();
            Ok(value)
        } else {
            Err(format!("invalid literal at byte {}", self.position))
        }
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.position;
        if self.bytes.get(self.position) == Some(&b'-') {
            self.position += 1;
        }
        let int_start = self.position;
        while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
            self.position += 1;
        }
        if self.position == int_start {
            return Err(format!("expected a digit at byte {}", self.position));
        }
        let mut end = self.position;
        let mut is_float = false;
        if self.bytes.get(end) == Some(&b'.') {
            is_float = true;
            end += 1;
            let frac_start = end;
            while matches!(self.bytes.get(end), Some(b'0'..=b'9')) {
                end += 1;
            }
            if end == frac_start {
                return Err(format!("expected fraction digits at byte {}", end));
            }
            self.position = end;
        }
        if matches!(self.bytes.get(self.position), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.position += 1;
            if matches!(self.bytes.get(self.position), Some(b'+') | Some(b'-')) {
                self.position += 1;
            }
            let exp_start = self.position;
            while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                self.position += 1;
            }
            if self.position == exp_start {
                return Err(format!("expected exponent digits at byte {}", self.position));
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position]).map_err(|_| "invalid number".to_string())?;
        if is_float {
            return text
                .parse::<f64>()
                .map(Json::Float)
                .map_err(|_| format!("float out of range at byte {start}"));
        }
        let negative = text.starts_with('-');
        let digits = text.strip_prefix('-').unwrap_or(text);
        match digits.parse::<u64>() {
            Ok(value) => {
                if negative {
                    if value > (i64::MAX as u64) + 1 {
                        return Err(format!("integer out of range at byte {start}"));
                    }
                    Ok(Json::Int((value as i128).wrapping_neg() as i64))
                } else {
                    Ok(Json::Uint(value))
                }
            }
            Err(_) => Err(format!("integer out of range at byte {start}")),
        }
    }
}

fn utf8_width(first: u8) -> Option<usize> {
    match first {
        0xc2..=0xdf => Some(2),
        0xe0..=0xef => Some(3),
        0xf0..=0xf4 => Some(4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_safetensors_header_shape() {
        let doc = r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"F16","shape":[2,3],"data_offsets":[0,12]}}"#;
        let value = parse(doc).expect("parses");
        let metadata = value.get("__metadata__").expect("metadata present");
        assert_eq!(metadata.get("format").and_then(Json::as_str), Some("pt"));
        let tensor = value.get("a.weight").expect("tensor present");
        let shape = tensor.get("shape").and_then(Json::as_array).expect("shape array");
        assert_eq!(shape[0].as_uint(), Some(2));
        assert_eq!(shape[1].as_uint(), Some(3));
        let offsets = tensor.get("data_offsets").and_then(Json::as_array).expect("offsets array");
        assert_eq!(offsets[1].as_uint(), Some(12));
    }

    #[test]
    fn parses_floats_and_large_exponents() {
        let value = parse(r#"{"eps":1e-06,"theta":1000000.0}"#).expect("parses");
        assert_eq!(value.get("eps").and_then(Json::as_float), Some(1e-6));
        assert_eq!(value.get("theta").and_then(Json::as_float), Some(1_000_000.0));
    }

    #[test]
    fn duplicate_keys_are_refused() {
        assert!(parse(r#"{"a":1,"a":2}"#).is_err());
    }

    #[test]
    fn trailing_data_is_refused() {
        assert!(parse(r#"{"a":1}x"#).is_err());
    }

    #[test]
    fn strings_with_escapes_round_trip() {
        let value = parse(r#""a\nb𝄞\u0041""#).expect("parses");
        assert_eq!(value.as_str(), Some("a\nb\u{1D11E}A"));
    }

    #[test]
    fn unmatched_surrogate_is_refused() {
        assert!(parse(r#""\ud800""#).is_err());
    }

    #[test]
    fn round_trip_preserves_members() {
        let doc = r#"{"b":"two","a":[1,2],"c":null}"#;
        let value = parse(doc).expect("parses");
        assert_eq!(to_string(&value), doc);
    }

    #[test]
    fn escaped_output_is_valid_input() {
        let value = Json::Object(vec![
            ("quote\"back\\slash".to_string(), Json::Str("line\nbreak\u{1}".to_string())),
            ("arabic".to_string(), Json::Str("العربية".to_string())),
        ]);
        let printed = to_string(&value);
        let reparsed = parse(&printed).expect("the writer's output parses");
        assert_eq!(reparsed, value);
    }

    #[test]
    fn escapes_control_characters() {
        assert_eq!(to_string(&Json::Str("\u{1}\u{1f}".to_string())), "\"\\u0001\\u001f\"");
    }
}
