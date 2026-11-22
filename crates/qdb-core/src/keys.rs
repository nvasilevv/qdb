//! Object key layout. See `docs/FORMAT.md`.
//!
//! User-supplied names are escaped so keys are valid on every backend and safe on
//! case-insensitive filesystems: only `[a-z0-9_-]` pass through, everything else
//! (including upper-case letters and `.`) becomes `%XX` per UTF-8 byte.

use crate::error::{QdbError, Result};

pub const REGISTRY_PREFIX: &str = "_qdb/libraries/";
const MAX_NAME_BYTES: usize = 255;

pub fn escape(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for b in name.bytes() {
        match b {
            b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn unescape(escaped: &str) -> Option<String> {
    let bytes = escaped.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = escaped.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

pub fn validate_name(kind: &str, name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(QdbError::invalid(format!("{kind} name must not be empty")));
    }
    if name.len() > MAX_NAME_BYTES {
        return Err(QdbError::invalid(format!(
            "{kind} name is longer than {MAX_NAME_BYTES} bytes"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(QdbError::invalid(format!(
            "{kind} name must not contain control characters"
        )));
    }
    Ok(())
}

/// Keys for one library.
#[derive(Debug, Clone)]
pub struct LibraryKeys {
    root: String,
}

impl LibraryKeys {
    pub fn new(library: &str) -> Self {
        Self {
            root: escape(library),
        }
    }

    pub fn config_key(library: &str) -> String {
        format!("{REGISTRY_PREFIX}{}", escape(library))
    }

    pub fn root_prefix(&self) -> String {
        format!("{}/", self.root)
    }

    pub fn symbols_prefix(&self) -> String {
        format!("{}/symbols/", self.root)
    }

    pub fn symbol(&self, symbol: &str) -> String {
        format!("{}{}", self.symbols_prefix(), escape(symbol))
    }

    /// Compacted symbol-list manifest on format v5 libraries. Starts with `.`, which
    /// [`escape`] encodes as `%2E`, so it can never collide with an escaped symbol name.
    pub fn symbol_manifest(&self) -> String {
        format!("{}.m", self.symbols_prefix())
    }

    /// Unique per-write add marker for `symbol` on format v5 libraries. Using a unique UUID per
    /// write ensures compaction only deletes the exact markers it observed and can never remove a
    /// concurrent delete-then-recreate write's marker.
    pub fn symbol_add(&self, symbol: &str) -> String {
        format!(
            "{}.a/{}/{}",
            self.symbols_prefix(),
            escape(symbol),
            uuid::Uuid::new_v4().simple()
        )
    }

    /// Unique deletion tombstone for `symbol` on format v5 libraries.
    pub fn symbol_tombstone(&self, symbol: &str) -> String {
        format!(
            "{}.d/{}/{}",
            self.symbols_prefix(),
            escape(symbol),
            uuid::Uuid::new_v4().simple()
        )
    }

    pub fn versions_prefix(&self, symbol: &str) -> String {
        format!("{}/versions/{}/", self.root, escape(symbol))
    }

    pub fn version(&self, symbol: &str, version: u64) -> String {
        format!("{}{version:020}", self.versions_prefix(symbol))
    }

    /// Per-symbol deletion epoch marker on format v5 libraries.
    /// `'~'` (`0x7E`) sorts strictly after all digits `'0'..'9'`, so `ListObjectsV2`
    /// `start-after` on any version key always observes this marker alongside new versions.
    pub fn version_delete_epoch(&self, symbol: &str) -> String {
        format!("{}~d", self.versions_prefix(symbol))
    }

    /// Prefix for pending version-deletion markers on format v5 libraries. Written before
    /// `delete_many` and removed after `~d` is bumped; while any key under this prefix exists,
    /// readers refuse to cache version lists so a crash mid-deletion can never leave phantom
    /// versions cached.
    pub fn version_delete_pending_prefix(&self, symbol: &str) -> String {
        format!("{}~p/", self.versions_prefix(symbol))
    }

    pub fn version_delete_pending(&self, symbol: &str, now_secs: u64) -> String {
        format!(
            "{}{now_secs:012}_{}",
            self.version_delete_pending_prefix(symbol),
            uuid::Uuid::new_v4().simple()
        )
    }

    pub fn new_index(&self, symbol: &str) -> String {
        format!(
            "{}/index/{}/{}",
            self.root,
            escape(symbol),
            uuid::Uuid::new_v4().simple()
        )
    }

    pub fn new_data(&self, symbol: &str) -> String {
        format!(
            "{}/data/{}/{}",
            self.root,
            escape(symbol),
            uuid::Uuid::new_v4().simple()
        )
    }

    pub fn snapshots_prefix(&self) -> String {
        format!("{}/snapshots/", self.root)
    }

    pub fn snapshot(&self, name: &str) -> String {
        format!("{}{}", self.snapshots_prefix(), escape(name))
    }
}

/// Parse the version number at the end of a version key.
pub fn version_from_key(key: &str) -> Option<u64> {
    key.rsplit('/').next()?.parse().ok()
}

/// Age in seconds of a timestamped pending version-deletion marker (`~p/{unix_secs:012}_{uuid}`),
/// or `None` if the key does not carry a timestamp prefix.
pub fn pending_delete_age_secs(pending_prefix: &str, key: &str, now_secs: u64) -> Option<u64> {
    let rest = key.strip_prefix(pending_prefix)?;
    let (ts_str, _) = rest.split_once('_')?;
    let ts: u64 = ts_str.parse().ok()?;
    Some(now_secs.saturating_sub(ts))
}

/// The unescaped name at the end of a key.
pub fn name_from_key(key: &str) -> Option<String> {
    unescape(key.rsplit('/').next()?)
}

/// Classification of a key listed under `{lib}/symbols/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolKeyKind {
    Manifest,
    /// Unique per-write v5 add marker (`{lib}/symbols/.a/{sym}/{uuid}`).
    Add(String),
    Tombstone(String),
    /// Legacy fixed-key symbol marker (`{lib}/symbols/{sym}`).
    Symbol(String),
    Other,
}

/// Parse one key under `symbols_prefix` (`{lib}/symbols/`).
pub fn parse_symbol_entry(prefix: &str, key: &str) -> SymbolKeyKind {
    let Some(rest) = key.strip_prefix(prefix) else {
        return SymbolKeyKind::Other;
    };
    if rest == ".m" {
        return SymbolKeyKind::Manifest;
    }
    if let Some(after) = rest.strip_prefix(".a/") {
        let Some((escaped, _)) = after.split_once('/') else {
            return SymbolKeyKind::Other;
        };
        return unescape(escaped).map_or(SymbolKeyKind::Other, SymbolKeyKind::Add);
    }
    if let Some(after) = rest.strip_prefix(".d/") {
        let Some((escaped, _)) = after.split_once('/') else {
            return SymbolKeyKind::Other;
        };
        return unescape(escaped).map_or(SymbolKeyKind::Other, SymbolKeyKind::Tombstone);
    }
    // Escaped symbol names never start with `.` (`escape` turns `.` into `%2E`).
    if rest.starts_with('.') || rest.contains('/') {
        return SymbolKeyKind::Other;
    }
    unescape(rest).map_or(SymbolKeyKind::Other, SymbolKeyKind::Symbol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_round_trips() {
        for name in ["abc", "AAPL", "a.b/c d", "über€", "%41", "..", "-_x9"] {
            let escaped = escape(name);
            assert!(
                escaped.bytes().all(|b| b.is_ascii_lowercase()
                    || b.is_ascii_digit()
                    || b"_-%ABCDEF".contains(&b)),
                "{escaped}"
            );
            assert_eq!(unescape(&escaped).as_deref(), Some(name));
        }
    }

    #[test]
    fn case_is_distinguished() {
        assert_ne!(escape("aapl"), escape("AAPL"));
        assert_ne!(escape("aapl").to_lowercase(), escape("AAPL").to_lowercase());
    }

    #[test]
    fn version_keys_sort_numerically() {
        let keys = LibraryKeys::new("lib");
        assert!(keys.version("s", 9) < keys.version("s", 10));
        assert_eq!(version_from_key(&keys.version("s", 42)), Some(42));
    }
}
