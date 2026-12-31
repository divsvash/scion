//! A small flag parser: `--key value`, `--key=value` and bare arguments.

use std::ffi::OsString;
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

use crate::gguf::error::{Error, Result};

pub struct Args {
    flags: Vec<(String, Option<String>)>,
    positional: Vec<String>,
}

impl Args {
    pub fn parse(raw: &[OsString]) -> Result<Self> {
        let mut flags = Vec::new();
        let mut positional = Vec::new();
        let mut index = 0;
        while index < raw.len() {
            let text = raw[index]
                .to_str()
                .ok_or_else(|| Error::Cli("arguments must be valid UTF-8".to_string()))?;
            match text.strip_prefix("--") {
                Some(rest) => {
                    let (key, value) = match rest.split_once('=') {
                        Some((key, value)) => (key.to_string(), Some(value.to_string())),
                        None => match raw.get(index + 1).and_then(|next| next.to_str()) {
                            Some(next) if !next.starts_with("--") => {
                                index += 1;
                                (rest.to_string(), Some(next.to_string()))
                            }
                            _ => (rest.to_string(), None),
                        },
                    };
                    flags.push((key, value));
                }
                None => positional.push(text.to_string()),
            }
            index += 1;
        }
        Ok(Self { flags, positional })
    }

    pub fn has(&self, key: &str) -> bool {
        self.flags.iter().any(|(name, _)| name == key)
    }

    pub fn value(&self, key: &str) -> Option<&str> {
        self.flags
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| value.as_deref())
    }

    pub fn require(&self, key: &str) -> Result<&str> {
        self.value(key)
            .ok_or_else(|| Error::Cli(format!("--{key} is required")))
    }

    pub fn number<T>(&self, key: &str) -> Result<Option<T>>
    where
        T: FromStr,
        T::Err: Display,
    {
        match self.value(key) {
            None => Ok(None),
            Some(text) => text
                .parse::<T>()
                .map(Some)
                .map_err(|err| Error::Cli(format!("--{key} {text} is not a number: {err}"))),
        }
    }

    pub fn positional(&self) -> &[String] {
        &self.positional
    }

    /// The single file argument a read command takes.
    pub fn one_path(&self, command: &str) -> Result<PathBuf> {
        match self.positional.as_slice() {
            [path] => Ok(PathBuf::from(path)),
            [] => Err(Error::Cli(format!(
                "{command} needs a file: scion {command} <file>"
            ))),
            _ => Err(Error::Cli(format!(
                "{command} takes one file, got {}: {}",
                self.positional.len(),
                self.positional.join(" ")
            ))),
        }
    }

    /// The two files a comparison takes.
    pub fn two_paths(&self, command: &str) -> Result<(PathBuf, PathBuf)> {
        match self.positional.as_slice() {
            [left, right] => Ok((PathBuf::from(left), PathBuf::from(right))),
            _ => Err(Error::Cli(format!(
                "{command} needs two files: scion {command} <a> <b>"
            ))),
        }
    }

    /// Reject flags the command does not understand rather than ignoring them.
    pub fn allow(&self, allowed: &[&str]) -> Result<()> {
        for (name, _) in &self.flags {
            if !allowed.contains(&name.as_str()) {
                return Err(Error::Cli(format!(
                    "unknown option --{name}; this command takes: {}",
                    if allowed.is_empty() {
                        "no options".to_string()
                    } else {
                        allowed
                            .iter()
                            .map(|name| format!("--{name}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &[&str]) -> Args {
        let raw: Vec<OsString> = raw.iter().map(OsString::from).collect();
        Args::parse(&raw).unwrap()
    }

    #[test]
    fn separates_flags_from_positional_arguments() {
        let args = parse(&["model.gguf", "--values", "--limit", "20"]);
        assert_eq!(args.positional(), ["model.gguf"]);
        assert!(args.has("values"));
        assert_eq!(args.value("limit"), Some("20"));
    }

    #[test]
    fn accepts_an_equals_form() {
        let args = parse(&["--tensor=blk.0.attn_q.weight"]);
        assert_eq!(args.value("tensor"), Some("blk.0.attn_q.weight"));
    }

    #[test]
    fn a_flag_without_a_value_stays_empty() {
        let args = parse(&["--in-place", "--tensor", "t"]);
        assert!(args.has("in-place"));
        assert_eq!(args.value("in-place"), None);
        assert_eq!(args.value("tensor"), Some("t"));
    }

    #[test]
    fn unknown_options_are_errors() {
        let args = parse(&["--out", "x.gguf"]);
        let err = args.allow(&["tensor"]).unwrap_err();
        assert!(err.to_string().contains("unknown option --out"));
    }

    #[test]
    fn numbers_are_checked() {
        let args = parse(&["--index", "12"]);
        assert_eq!(args.number::<u64>("index").unwrap(), Some(12));
        let args = parse(&["--index", "twelve"]);
        assert!(args.number::<u64>("index").is_err());
    }
}
