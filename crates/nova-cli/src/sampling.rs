//! CLI sampling-flag parser and validator matching `nova_engine::SamplingConfig`.
//!
//! Zero external dependencies (`std` only, ADR-0010).
//! Defaults preserve the existing greedy CLI behavior (`temperature = 0.0`,
//! `top_k = 0`, `top_p = 1.0`, `min_p = 0.0`, `repetition_penalty = 1.0`).

use nova_engine::SamplingConfig;

/// Greedy sampling preset matching `nova-cli`'s historical default.
pub const GREEDY_DEFAULTS: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

/// Result of attempting to parse a single CLI flag/value pair as a sampling option.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplingFlagParse {
    /// The flag was recognized and applied to the config.
    Applied,
    /// The flag was not a sampling flag; the caller should handle it.
    Unrecognized,
    /// The flag matched a sampling option but its value was invalid.
    Invalid(String),
}

/// Apply one `(flag, value)` pair to `config`, validating ranges to match
/// `nova_engine::sample::SamplingConfig::validate`.
pub fn apply_sampling_flag(
    config: &mut SamplingConfig,
    flag: &str,
    value: &str,
) -> SamplingFlagParse {
    match flag {
        "--temperature" => match value.parse::<f32>() {
            Ok(v) if v.is_finite() && v >= 0.0 => {
                config.temperature = v;
                SamplingFlagParse::Applied
            }
            _ => SamplingFlagParse::Invalid(format!(
                "invalid --temperature {value:?} (expected finite f32 >= 0.0)"
            )),
        },
        "--top-k" => match value.parse::<u32>() {
            Ok(v) => {
                config.top_k = v;
                SamplingFlagParse::Applied
            }
            _ => SamplingFlagParse::Invalid(format!(
                "invalid --top-k {value:?} (expected u32 >= 0; 0 disables)"
            )),
        },
        "--top-p" => match value.parse::<f32>() {
            Ok(v) if v.is_finite() && v > 0.0 && v <= 1.0 => {
                config.top_p = v;
                SamplingFlagParse::Applied
            }
            _ => SamplingFlagParse::Invalid(format!(
                "invalid --top-p {value:?} (expected finite f32 in (0.0, 1.0])"
            )),
        },
        "--min-p" => match value.parse::<f32>() {
            Ok(v) if v.is_finite() && v >= 0.0 && v < 1.0 => {
                config.min_p = v;
                SamplingFlagParse::Applied
            }
            _ => SamplingFlagParse::Invalid(format!(
                "invalid --min-p {value:?} (expected finite f32 in [0.0, 1.0))"
            )),
        },
        "--repeat-penalty" => match value.parse::<f32>() {
            Ok(v) if v.is_finite() && v >= 1.0 => {
                config.repetition_penalty = v;
                SamplingFlagParse::Applied
            }
            _ => SamplingFlagParse::Invalid(format!(
                "invalid --repeat-penalty {value:?} (expected finite f32 >= 1.0)"
            )),
        },
        _ => SamplingFlagParse::Unrecognized,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_greedy_contract() {
        let cfg = GREEDY_DEFAULTS;
        assert_eq!(cfg.temperature, 0.0);
        assert_eq!(cfg.top_k, 0);
        assert_eq!(cfg.top_p, 1.0);
        assert_eq!(cfg.min_p, 0.0);
        assert_eq!(cfg.repetition_penalty, 1.0);
    }

    #[test]
    fn applies_valid_sampling_flags() {
        let mut cfg = GREEDY_DEFAULTS;
        assert_eq!(apply_sampling_flag(&mut cfg, "--temperature", "0.7"), SamplingFlagParse::Applied);
        assert_eq!(apply_sampling_flag(&mut cfg, "--top-k", "40"), SamplingFlagParse::Applied);
        assert_eq!(apply_sampling_flag(&mut cfg, "--top-p", "0.9"), SamplingFlagParse::Applied);
        assert_eq!(apply_sampling_flag(&mut cfg, "--min-p", "0.05"), SamplingFlagParse::Applied);
        assert_eq!(apply_sampling_flag(&mut cfg, "--repeat-penalty", "1.1"), SamplingFlagParse::Applied);
        assert_eq!(cfg.temperature, 0.7);
        assert_eq!(cfg.top_k, 40);
        assert_eq!(cfg.top_p, 0.9);
        assert_eq!(cfg.min_p, 0.05);
        assert_eq!(cfg.repetition_penalty, 1.1);
    }

    #[test]
    fn rejects_out_of_range_and_non_finite_values() {
        let mut cfg = GREEDY_DEFAULTS;
        assert!(matches!(apply_sampling_flag(&mut cfg, "--temperature", "-0.1"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--temperature", "NaN"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--top-k", "-1"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--top-p", "0.0"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--top-p", "1.5"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--min-p", "1.0"), SamplingFlagParse::Invalid(_)));
        assert!(matches!(apply_sampling_flag(&mut cfg, "--repeat-penalty", "0.9"), SamplingFlagParse::Invalid(_)));
        assert_eq!(cfg, GREEDY_DEFAULTS, "invalid flags must not mutate config");
    }

    #[test]
    fn leaves_unknown_flags_to_caller() {
        let mut cfg = GREEDY_DEFAULTS;
        assert_eq!(apply_sampling_flag(&mut cfg, "--model", "x.nvm"), SamplingFlagParse::Unrecognized);
        assert_eq!(cfg, GREEDY_DEFAULTS);
    }
}
