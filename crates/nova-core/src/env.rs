//! Environment-variable reads.
//!
//! One function, no policy: return the variable's value verbatim, or
//! `None` when the variable is unset (or not valid Unicode). The boundary
//! exists so no crate outside `nova-core` calls `std::env::var*` directly.
//!
//! Compile-time reads (`env!()`, `consts::ARCH`) are not OS reads and are
//! deliberately not covered — they are baked into the binary. Temporary
//! directory queries (`std::env::temp_dir()`) are path discovery, not
//! OS data, and are allowed anywhere.

/// The value of environment variable `key`, verbatim, or `None`.
///
/// Does not trim; does not interpret; never panics on a missing key.
pub fn var(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

/// The value of environment variable `key` as an [`OsString`], or `None`.
///
/// Unlike [`var`], this preserves non-Unicode values byte-for-byte; callers
/// that only need a path should prefer it.
///
/// [`OsString`]: std::ffi::OsString
pub fn var_os(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key)
}

#[cfg(test)]
mod tests {
    #[test]
    fn var_of_an_unset_variable_is_none() {
        // A variable no sane process sets; unique enough to be stable.
        assert_eq!(crate::env::var("NOVA_CORE_PROBE_DEFINITELY_UNSET_e9b2a1"), None);
    }

    #[test]
    fn var_of_a_set_variable_round_trips_verbatim() {
        const KEY: &str = "NOVA_CORE_PROBE_env_roundtrip_9f7b2c";
        std::env::set_var(KEY, "verbatim value  with spaces");
        assert_eq!(
            crate::env::var(KEY).as_deref(),
            Some("verbatim value  with spaces")
        );
        std::env::remove_var(KEY);
    }

    #[test]
    fn var_os_of_an_unset_variable_is_none() {
        assert_eq!(crate::env::var_os("NOVA_CORE_PROBE_OS_DEFINITELY_UNSET_4c1d"), None);
    }

    #[test]
    fn var_os_round_trips_a_value() {
        const KEY: &str = "NOVA_CORE_PROBE_env_os_roundtrip_4c1d";
        std::env::set_var(KEY, "os value");
        assert_eq!(
            crate::env::var_os(KEY).as_deref(),
            Some(std::ffi::OsStr::new("os value"))
        );
        std::env::remove_var(KEY);
    }

    #[cfg(unix)]
    #[test]
    fn var_os_preserves_non_unicode_bytes_where_var_returns_none() {
        use std::os::unix::ffi::OsStringExt;

        const KEY: &str = "NOVA_CORE_PROBE_env_os_non_unicode_4c1d";
        let value = std::ffi::OsString::from_vec(vec![b'n', 0x80, b'v']);
        std::env::set_var(KEY, &value);
        assert_eq!(crate::env::var_os(KEY), Some(value));
        assert_eq!(crate::env::var(KEY), None, "var documents non-Unicode as None");
        std::env::remove_var(KEY);
    }
}
