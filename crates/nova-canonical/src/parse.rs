//! The canonical reader.
//!
//! A strict JSON parser that produces [`crate::value::Value`] values.
//!
//! # Behaviour on malformed input
//!
//! The parser never panics and never aborts. Every failure is a
//! [`ParseError`] carrying a machine-readable [`ParseErrorKind`], a human
//! message, and the byte offset at which the problem was found. A caller
//! maps those kinds onto the project's diagnostic codes in `nova-request`
//! (W3) — this crate does not know the code registry, and does not invent
//! one.
//!
//! # Duplicate keys
//!
//! A duplicate key in an object is an **error**, not a silent last-wins. The
//! reason is that a duplicate key means the document says two different
//! things about the same member, and a canonical form cannot represent that
//! ambiguity: the canonical form of an object has exactly one value per key.
//! Rejecting the input is therefore the only behaviour that is both defined
//! and lossless.
//!
//! # Limits
//!
//! The parser bounds the depth of nesting it will accept
//! ([`ParseLimits::max_depth`]) and the length of the input
//! ([`ParseLimits::max_bytes`]). Both bounds exist because this parser reads
//! bytes from an untrusted or semi-trusted source, and ADR-0025 pillar 1
//! requires that "every deserialiser declares the maximum size of the
//! structures it will allocate from an untrusted length field, and refuses
//! beyond it".

use crate::value::{Object, Value};

/// The kinds of failure the parser reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseErrorKind {
    /// The input ended in the middle of a value.
    UnexpectedEnd,
    /// A character appeared where the grammar does not allow it.
    UnexpectedToken,
    /// A number was malformed or out of range.
    InvalidNumber,
    /// A string literal was not closed.
    UnterminatedString,
    /// A string contained an unsupported escape sequence.
    InvalidEscape,
    /// An object contained the same key twice.
    DuplicateKey,
    /// Content followed the end of the document.
    TrailingContent,
    /// The input was nested deeper than the limit allows.
    DepthLimitExceeded,
    /// The input was longer than the limit allows.
    InputTooLarge,
    /// The input was not valid UTF-8.
    InvalidUtf8,
}

impl ParseErrorKind {
    /// A short, stable name for the failure kind.
    ///
    /// The name is stable so a caller may branch on it; it is not a
    /// diagnostic code, and this crate does not assign one.
    pub const fn as_str(self) -> &'static str {
        match self {
            ParseErrorKind::UnexpectedEnd => "unexpected_end",
            ParseErrorKind::UnexpectedToken => "unexpected_token",
            ParseErrorKind::InvalidNumber => "invalid_number",
            ParseErrorKind::UnterminatedString => "unterminated_string",
            ParseErrorKind::InvalidEscape => "invalid_escape",
            ParseErrorKind::DuplicateKey => "duplicate_key",
            ParseErrorKind::TrailingContent => "trailing_content",
            ParseErrorKind::DepthLimitExceeded => "depth_limit_exceeded",
            ParseErrorKind::InputTooLarge => "input_too_large",
            ParseErrorKind::InvalidUtf8 => "invalid_utf8",
        }
    }
}

/// A parse failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    kind: ParseErrorKind,
    message: String,
    offset: usize,
}

impl ParseError {
    /// The kind of failure.
    pub fn kind(&self) -> ParseErrorKind {
        self.kind
    }

    /// A human-readable description of the failure.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The byte offset at which the failure was detected.
    pub fn offset(&self) -> usize {
        self.offset
    }
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} at byte offset {}: {}",
            self.kind.as_str(),
            self.offset,
            self.message
        )
    }
}

impl std::error::Error for ParseError {}

/// The bounds the parser enforces on its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLimits {
    /// The maximum nesting depth accepted.
    ///
    /// The default is 64. The published request constraint
    /// `max_request_bytes` bounds the size of a request; the depth bound is
    /// the parser's own, and is declared here rather than being implicit.
    pub max_depth: usize,
    /// The maximum input length in bytes accepted.
    ///
    /// The default is 16 MiB, matching the published `max_request_bytes`
    /// constraint of `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5.
    pub max_bytes: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        ParseLimits {
            max_depth: 64,
            max_bytes: 16 * 1024 * 1024,
        }
    }
}

/// Parses a JSON document with the default limits.
pub fn parse(input: &str) -> Result<Value, ParseError> {
    parse_with_limits(input, ParseLimits::default())
}

/// Parses a JSON document with explicit limits.
pub fn parse_with_limits(input: &str, limits: ParseLimits) -> Result<Value, ParseError> {
    let mut parser = Parser {
        input: input.as_bytes(),
        pos: 0,
        limits,
        depth: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.pos != parser.input.len() {
        return Err(parser.error(
            ParseErrorKind::TrailingContent,
            "content follows the end of the document",
        ));
    }
    Ok(value)
}

struct Parser<'a> {
    input: &'a [u8],
    pos: usize,
    limits: ParseLimits,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, kind: ParseErrorKind, message: &str) -> ParseError {
        ParseError {
            kind,
            message: message.to_owned(),
            offset: self.pos,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek() {
            match byte {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn expect(&mut self, expected: u8, message: &str) -> Result<(), ParseError> {
        match self.bump() {
            Some(byte) if byte == expected => Ok(()),
            Some(_) => {
                self.pos -= 1;
                Err(self.error(ParseErrorKind::UnexpectedToken, message))
            }
            None => Err(self.error(ParseErrorKind::UnexpectedEnd, message)),
        }
    }

    fn parse_value(&mut self) -> Result<Value, ParseError> {
        if self.input.len() > self.limits.max_bytes {
            return Err(self.error(
                ParseErrorKind::InputTooLarge,
                "the input exceeds the maximum accepted size",
            ));
        }
        if self.depth > self.limits.max_depth {
            return Err(self.error(
                ParseErrorKind::DepthLimitExceeded,
                "the input is nested deeper than the limit allows",
            ));
        }
        match self.peek() {
            None => Err(self.error(ParseErrorKind::UnexpectedEnd, "the input ended")),
            Some(b'n') => self.parse_literal("null", Value::Null),
            Some(b't') => self.parse_literal("true", Value::Bool(true)),
            Some(b'f') => self.parse_literal("false", Value::Bool(false)),
            Some(b'"') => {
                let text = self.parse_string()?;
                Ok(Value::Str(text))
            }
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(byte) if byte == b'-' || byte.is_ascii_digit() => self.parse_number(),
            Some(_) => Err(self.error(
                ParseErrorKind::UnexpectedToken,
                "a character appeared where a value was expected",
            )),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Value) -> Result<Value, ParseError> {
        let end = self.pos + literal.len();
        if end <= self.input.len() && &self.input[self.pos..end] == literal.as_bytes() {
            self.pos = end;
            Ok(value)
        } else {
            Err(self.error(
                ParseErrorKind::UnexpectedToken,
                "a literal was expected at this position",
            ))
        }
    }

    fn parse_array(&mut self) -> Result<Value, ParseError> {
        self.expect(b'[', "an array was expected")?;
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                Some(_) => {
                    self.pos -= 1;
                    return Err(self.error(
                        ParseErrorKind::UnexpectedToken,
                        "a comma or a closing bracket was expected",
                    ));
                }
                None => {
                    return Err(self.error(
                        ParseErrorKind::UnexpectedEnd,
                        "the array was not closed",
                    ))
                }
            }
        }
        self.depth -= 1;
        Ok(Value::Array(items))
    }

    fn parse_object(&mut self) -> Result<Value, ParseError> {
        self.expect(b'{', "an object was expected")?;
        self.depth += 1;
        let mut object = Object::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(object));
        }
        loop {
            self.skip_whitespace();
            if self.peek().is_none() {
                // The document ended where a member name was expected. No
                // token appeared, so this is an end-of-input condition
                // rather than an unexpected token.
                return Err(self.error(ParseErrorKind::UnexpectedEnd, "the object was not closed"));
            }
            if self.peek() != Some(b'"') {
                return Err(self.error(
                    ParseErrorKind::UnexpectedToken,
                    "a member name was expected",
                ));
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':', "a colon was expected after the member name")?;
            self.skip_whitespace();
            let value = self.parse_value()?;
            if object.get(&key).is_some() {
                return Err(self.error(
                    ParseErrorKind::DuplicateKey,
                    "the object contains the same key twice",
                ));
            }
            object.insert(key, value);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                Some(_) => {
                    self.pos -= 1;
                    return Err(self.error(
                        ParseErrorKind::UnexpectedToken,
                        "a comma or a closing brace was expected",
                    ));
                }
                None => {
                    return Err(self.error(
                        ParseErrorKind::UnexpectedEnd,
                        "the object was not closed",
                    ))
                }
            }
        }
        self.depth -= 1;
        Ok(Value::Object(object))
    }

    fn parse_string(&mut self) -> Result<String, ParseError> {
        self.expect(b'"', "a string was expected")?;
        let mut out = String::new();
        loop {
            let byte = match self.bump() {
                Some(byte) => byte,
                None => {
                    return Err(self.error(
                        ParseErrorKind::UnterminatedString,
                        "the string was not closed",
                    ))
                }
            };
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = match self.bump() {
                        Some(escape) => escape,
                        None => {
                            return Err(self.error(
                                ParseErrorKind::UnterminatedString,
                                "the string was not closed",
                            ))
                        }
                    };
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let ch = if (0xD800..0xDC00).contains(&first) {
                                // A high surrogate must be followed by a low one.
                                if self.peek() != Some(b'\\') {
                                    return Err(self.error(
                                        ParseErrorKind::InvalidEscape,
                                        "a high surrogate must be followed by a low surrogate",
                                    ));
                                }
                                self.pos += 1;
                                if self.peek() != Some(b'u') {
                                    return Err(self.error(
                                        ParseErrorKind::InvalidEscape,
                                        "a high surrogate must be followed by a low surrogate",
                                    ));
                                }
                                self.pos += 1;
                                let second = self.parse_hex4()?;
                                if !(0xDC00..0xE000).contains(&second) {
                                    return Err(self.error(
                                        ParseErrorKind::InvalidEscape,
                                        "a high surrogate must be followed by a low surrogate",
                                    ));
                                }
                                let combined = 0x10000
                                    + ((first as u32 - 0xD800) << 10)
                                    + (second as u32 - 0xDC00);
                                char::from_u32(combined).ok_or_else(|| {
                                    self.error(
                                        ParseErrorKind::InvalidEscape,
                                        "the escape sequence does not denote a character",
                                    )
                                })?
                            } else if (0xDC00..0xE000).contains(&first) {
                                return Err(self.error(
                                    ParseErrorKind::InvalidEscape,
                                    "a low surrogate must not stand alone",
                                ));
                            } else {
                                char::from_u32(first as u32).ok_or_else(|| {
                                    self.error(
                                        ParseErrorKind::InvalidEscape,
                                        "the escape sequence does not denote a character",
                                    )
                                })?
                            };
                            out.push(ch);
                        }
                        _ => {
                            return Err(self.error(
                                ParseErrorKind::InvalidEscape,
                                "the escape sequence is not supported",
                            ))
                        }
                    }
                }
                byte if byte < 0x20 => {
                    return Err(self.error(
                        ParseErrorKind::UnexpectedToken,
                        "a control character must be escaped in a string",
                    ))
                }
                byte if byte < 0x80 => out.push(byte as char),
                _ => {
                    // A multi-byte UTF-8 sequence: copy the whole character.
                    let start = self.pos - 1;
                    let width = utf8_width(byte);
                    let end = start + width;
                    if end > self.input.len() {
                        return Err(self.error(
                            ParseErrorKind::InvalidUtf8,
                            "the input ends in the middle of a character",
                        ));
                    }
                    let chunk = &self.input[start..end];
                    match std::str::from_utf8(chunk) {
                        Ok(text) => {
                            out.push_str(text);
                            self.pos = end;
                        }
                        Err(_) => {
                            return Err(self.error(
                                ParseErrorKind::InvalidUtf8,
                                "the input is not valid UTF-8",
                            ))
                        }
                    }
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ParseError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let byte = match self.bump() {
                Some(byte) => byte,
                None => {
                    return Err(self.error(
                        ParseErrorKind::UnexpectedEnd,
                        "the escape sequence was truncated",
                    ))
                }
            };
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => {
                    self.pos -= 1;
                    return Err(self.error(
                        ParseErrorKind::InvalidEscape,
                        "the escape sequence does not contain four hexadecimal digits",
                    ));
                }
            };
            value = value * 16 + digit as u16;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value, ParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        // The integer part: a single zero, or a non-zero digit followed by digits.
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(byte) if byte.is_ascii_digit() => {
                while matches!(self.peek(), Some(b) if b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(self.error(
                    ParseErrorKind::InvalidNumber,
                    "the number has no integer part",
                ))
            }
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b) if b.is_ascii_digit()) {
                return Err(self.error(
                    ParseErrorKind::InvalidNumber,
                    "the number has no digits after the decimal point",
                ));
            }
            while matches!(self.peek(), Some(b) if b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b) if b.is_ascii_digit()) {
                return Err(self.error(
                    ParseErrorKind::InvalidNumber,
                    "the number has no digits in its exponent",
                ));
            }
            while matches!(self.peek(), Some(b) if b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.input[start..self.pos]).map_err(|_| {
            self.error(
                ParseErrorKind::InvalidUtf8,
                "the number is not valid UTF-8",
            )
        })?;
        if is_float {
            let value: f64 = text.parse().map_err(|_| {
                self.error(ParseErrorKind::InvalidNumber, "the number is out of range")
            })?;
            Ok(Value::Float(value))
        } else {
            match text.parse::<i64>() {
                Ok(value) => Ok(Value::Int(value)),
                Err(_) => Err(self.error(
                    ParseErrorKind::InvalidNumber,
                    "the integer is out of range",
                )),
            }
        }
    }
}

/// The number of bytes in the UTF-8 sequence that starts with `first`.
///
/// The leading byte of a UTF-8 sequence encodes its own length. A byte that
/// cannot start a sequence is reported as a width of one, and the caller's
/// validation of the chunk rejects it.
fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => 1,
    }
}
