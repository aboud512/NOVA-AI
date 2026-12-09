//! The canonical JSON value model.
//!
//! This is the *value* half of the canonical representation: a JSON document
//! reduced to the forms the canonical form can express, with the properties
//! ADR-0024 requires of a canonical artefact.
//!
//! # Why the model is what it is
//!
//! The canonical form must be **total** (every value has one encoding),
//! **deterministic** (the same logical content always produces the same bytes)
//! and **lossless** (parsing the canonical form yields a logically identical
//! value). Those three properties drive every choice below.
//!
//! * An **object** is a `BTreeMap`, not a `HashMap`. The map's iteration order
//!   is the byte-ascending order of its keys, so the canonical order never
//!   depends on hash iteration order — which ADR-0024 forbids explicitly.
//! * A **number** is either an integer or a float, and the two are distinct.
//!   The distinction is preserved because the request schema has fields whose
//!   meaning depends on it (`resources.mem_bytes` is an integer, `sampling.temperature`
//!   is a float), and because collapsing them would make the canonical form
//!   lossy.
//! * A **float** is carried as an `f64` and written in its shortest
//!   round-tripping form. The value is stored as a number rather than as
//!   text so that equality is numeric equality, and the text is produced at
//!   write time by one fixed rule.
//!
//! # What this module does not do
//!
//! It does not validate a document against a schema, does not interpret
//! numbers against a declared type, and does not know about the request
//! contract. Those belong to `nova-request` (W3) and `nova-validate` (W6).

use std::collections::BTreeMap;

/// A canonical JSON value.
///
/// The variants are exactly those the canonical form can express. There is no
/// `Null` in the published document schemas' hot paths, but it is part of JSON
/// and is represented here so the model is complete.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// JSON `null`.
    Null,
    /// JSON `true` / `false`.
    Bool(bool),
    /// A JSON integer.
    ///
    /// Integers are held as `i64`. A JSON number written without a fraction
    /// or exponent that does not fit in an `i64` is rejected at parse time
    /// rather than silently degraded to a float.
    Int(i64),
    /// A JSON number with a fraction or an exponent.
    Float(f64),
    /// A JSON string.
    Str(String),
    /// A JSON array.
    ///
    /// Arrays are ordered: the canonical form preserves their order exactly.
    Array(Vec<Value>),
    /// A JSON object.
    ///
    /// The map is ordered by the byte-ascending order of its keys, which is
    /// the canonical key order.
    Object(Object),
}

/// A canonical JSON object.
///
/// The backing map is a `BTreeMap`, so iteration — and therefore the canonical
/// key order — is the ascending byte order of the UTF-8 encoding of the keys,
/// independent of insertion order and of any hash seed.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Object {
    entries: BTreeMap<String, Value>,
}

impl Object {
    /// An empty object.
    pub fn new() -> Self {
        Object {
            entries: BTreeMap::new(),
        }
    }

    /// Inserts a member, replacing any member with the same key.
    ///
    /// Replacement is the behaviour of a map, and the canonical form does not
    /// record insertion order, so replacing and inserting produce the same
    /// canonical bytes. Duplicate-key handling at *parse* time is stricter:
    /// see [`Object::insert_unique`].
    pub fn insert(&mut self, key: impl Into<String>, value: Value) -> Option<Value> {
        self.entries.insert(key.into(), value)
    }

    /// Inserts a member, refusing to replace an existing one.
    ///
    /// Returns the previous value when the key was already present, so a
    /// caller building a document can detect a duplicate rather than
    /// silently losing one. The canonical form itself has no duplicate keys:
    /// an object *is* a mapping.
    pub fn insert_unique(&mut self, key: impl Into<String>, value: Value) -> Option<Value> {
        let key = key.into();
        if self.entries.contains_key(&key) {
            return self.entries.get(&key).cloned();
        }
        self.entries.insert(key, value)
    }

    /// The member with the given key, if present.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.get(key)
    }

    /// Whether the object has no members.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The number of members.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The members, in canonical key order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.entries.iter()
    }

    /// The member keys, in canonical key order.
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }
}

impl FromIterator<(String, Value)> for Object {
    fn from_iter<T: IntoIterator<Item = (String, Value)>>(iter: T) -> Self {
        let mut object = Object::new();
        for (key, value) in iter {
            object.insert(key, value);
        }
        object
    }
}

impl Value {
    /// Builds an object value from its members.
    pub fn object(entries: impl IntoIterator<Item = (String, Value)>) -> Value {
        Value::Object(entries.into_iter().collect())
    }

    /// Builds a string value.
    pub fn string(text: impl Into<String>) -> Value {
        Value::Str(text.into())
    }

    /// The number of members an object has, or `None` for other values.
    pub fn object_len(&self) -> Option<usize> {
        match self {
            Value::Object(object) => Some(object.len()),
            _ => None,
        }
    }

    /// The member with the given key, if this value is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(object) => object.get(key),
            _ => None,
        }
    }

    /// The member keys, in canonical key order, if this value is an object.
    pub fn as_object_keys(&self) -> Vec<String> {
        match self {
            Value::Object(object) => object.keys().cloned().collect(),
            _ => Vec::new(),
        }
    }

    /// Whether this value is `null`.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// The string this value carries, or `None` for other values.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(text) => Some(text),
            _ => None,
        }
    }

    /// The boolean this value carries, or `None` for other values.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The integer this value carries, or `None` for other values.
    ///
    /// A float is **not** an integer: the distinction is preserved by the
    /// canonical form and is not collapsed here.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(value) => Some(*value),
            _ => None,
        }
    }

    /// The float this value carries, or `None` for other values.
    ///
    /// An integer is **not** a float: the distinction is preserved.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// The array this value carries, or `None` for other values.
    pub fn as_array(&self) -> &[Value] {
        match self {
            Value::Array(entries) => entries,
            _ => &[],
        }
    }

    /// The object this value carries, or `None` for other values.
    pub fn as_object(&self) -> Option<&Object> {
        match self {
            Value::Object(object) => Some(object),
            _ => None,
        }
    }
}
