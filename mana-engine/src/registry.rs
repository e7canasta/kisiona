//! Component registry — maps TOML `type`/`backend` strings to factories.
//!
//! Modeled after Symphonia's `CodecRegistry` pattern. Global registries
//! provide runtime-swappable implementations for each pipeline stage.

use crate::traits::{Annotator, FrameSource, InferBackend, Postprocessor};
use mana_core::ManaError;
use std::collections::HashMap;
use std::sync::Mutex;

type Factory<T> = Box<dyn Fn(&toml::Value) -> Result<Box<T>, ManaError> + Send>;

/// Component registry: maps `&str` keys to factory closures.
pub struct Registry<T: ?Sized> {
    factories: HashMap<&'static str, Factory<T>>,
}

impl<T: ?Sized> Registry<T> {
    fn new() -> Self {
        Self {
            factories: HashMap::new(),
        }
    }

    /// Register an implementation under the given key.
    pub fn register(
        &mut self,
        key: &'static str,
        factory: impl Fn(&toml::Value) -> Result<Box<T>, ManaError> + Send + 'static,
    ) {
        self.factories.insert(key, Box::new(factory));
    }

    /// Build an instance for `key` using the provided TOML config.
    ///
    /// Returns a [`ManaError::Config`] if `key` is unknown.
    pub fn build(&self, key: &str, config: &toml::Value) -> Result<Box<T>, ManaError> {
        self.factories.get(key).ok_or_else(|| {
            let keys: Vec<&str> = self.factories.keys().copied().collect();
            ManaError::config(format!(
                "unknown component '{}'. available in this build: {:?}",
                key, keys,
            ))
        })?(config)
    }
}

// ── global registries ────────────────────────────────────────────

/// [`Mutex`]-wrapped registry for thread-safe global access.
struct SyncCell<T>(Mutex<T>);

// SAFETY: Mutex is Send + Sync when T is Send.
unsafe impl<T: Send> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    fn new(val: T) -> Self {
        Self(Mutex::new(val))
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, T> {
        self.0.lock().expect("registry mutex poisoned")
    }
}

/// Extract a required string key from a TOML table with a descriptive error.
pub(crate) fn require_str<'a>(
    value: &'a toml::Value,
    key: &str,
    context: &str,
) -> Result<&'a str, ManaError> {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| ManaError::config(format!("{context}: `{key}` must be a string")))
}

macro_rules! declare_registry {
    ($static_name:ident, $accessor:ident, $trait:ty) => {
        #[allow(non_snake_case)]
        fn $static_name() -> &'static std::sync::OnceLock<SyncCell<Registry<$trait>>> {
            static REG: std::sync::OnceLock<SyncCell<Registry<$trait>>> =
                std::sync::OnceLock::new();
            &REG
        }

        #[allow(non_snake_case)]
        pub(crate) fn $accessor() -> std::sync::MutexGuard<'static, Registry<$trait>> {
            $static_name()
                .get_or_init(|| SyncCell::new(Registry::new()))
                .lock()
        }
    };
}

declare_registry!(SRC, sources, dyn FrameSource);
declare_registry!(BKND, backends, dyn InferBackend);
declare_registry!(POST, postprocessors, dyn Postprocessor);
declare_registry!(ANNOT, annotators, dyn Annotator);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_key_returns_error() {
        let mut reg = Registry::<dyn FrameSource>::new();
        reg.register("test", |_config| Err(ManaError::config("nope")));

        let result = reg.build("nonexistent", &toml::Value::String("x".into()));
        assert!(result.is_err());
        let msg = if let Err(e) = result {
            format!("{e}")
        } else {
            String::new()
        };
        assert!(msg.contains("unknown component 'nonexistent'"));
    }

    #[test]
    fn registration_and_build_roundtrip() {
        let mut reg = Registry::<dyn FrameSource>::new();
        reg.register("test", |_config| Err(ManaError::config("test factory")));

        let result = reg.build("test", &toml::Value::String("x".into()));
        let msg = if let Err(e) = result {
            format!("{e}")
        } else {
            String::new()
        };
        assert_eq!(msg, "config error: test factory");
    }
}
