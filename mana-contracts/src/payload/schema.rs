//! Schema-version validation for wire payloads.
//!
//! Every payload in this module begins with a `schema_version: u32` field
//! and exposes a matching `SCHEMA_VERSION` constant.  On the same host
//! iceoryx2 already refuses to connect publishers and subscribers whose
//! `#[repr(C)]` layout differs (its `TypeId` check *fails closed*).  But two
//! risks remain:
//!
//! - **Cross-host** ([`mana-bus-zenoh`]): bytes arrive as an opaque buffer
//!   and are reinterpreted as a typed payload.  A layout change that keeps
//!   the same *size* (e.g. repurposing reserved padding, or reinterpreting a
//!   field) passes a size check yet means something different — reinterpreting
//!   it *fails open* into silent corruption.
//! - **Mixed versions during a rolling/OTA upgrade**, where a vN producer and
//!   a vN-1 consumer transiently coexist.
//!
//! [`check_schema`] closes both: it validates exact size **and** the leading
//! `schema_version` before any reinterpretation, turning a silent mismatch
//! into an explicit, droppable [`SchemaError`].
//!
//! [`mana-bus-zenoh`]: https://docs.rs/mana-bus-zenoh

/// A wire payload that carries its `schema_version` as the leading `u32`
/// field — the convention every `mana-bus` payload follows.
///
/// Implementors are `#[repr(C)]` `Pod` types whose first field is
/// `schema_version: u32`; [`wire_schema_version`] relies on that offset.
pub trait BusPayload: bytemuck::Pod {
    /// Wire schema version this build produces and expects.  Bump on any
    /// layout change that is **not** backward-compatible (see PROTOCOL.md §7).
    const SCHEMA_VERSION: u32;
}

/// Why a received byte buffer was rejected before being reinterpreted as a
/// typed payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SchemaError {
    /// Buffer length does not match `size_of::<T>()` — a field was added,
    /// removed, or an array resized.
    #[error("size mismatch: got {got} bytes, expected {expected}")]
    Size {
        /// Bytes actually received.
        got: usize,
        /// Bytes the local build expects for this payload type.
        expected: usize,
    },
    /// Same size, different `schema_version` — an incompatible same-size
    /// change, or a producer/consumer on different releases.
    #[error("schema version mismatch: got v{got}, expected v{expected}")]
    Version {
        /// Version stamped into the received buffer.
        got: u32,
        /// Version this build expects.
        expected: u32,
    },
}

/// Read the leading `schema_version` from raw payload bytes without
/// reinterpreting the whole struct.  Returns `None` for buffers shorter than
/// four bytes.
#[must_use]
pub fn wire_schema_version(bytes: &[u8]) -> Option<u32> {
    bytes
        .get(..4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// Validate that `bytes` may be safely reinterpreted as `T`: exact size and a
/// matching schema version.  Allocation-free and panic-free — the caller can
/// drop-and-count rejected buffers instead of corrupting downstream state.
///
/// # Errors
/// Returns [`SchemaError::Size`] on a length mismatch and
/// [`SchemaError::Version`] when the leading `schema_version` differs from
/// [`T::SCHEMA_VERSION`](BusPayload::SCHEMA_VERSION).
pub fn check_schema<T: BusPayload>(bytes: &[u8]) -> Result<(), SchemaError> {
    let expected = core::mem::size_of::<T>();
    if bytes.len() != expected {
        return Err(SchemaError::Size {
            got: bytes.len(),
            expected,
        });
    }
    // Size matched, so there are at least four bytes for the leading field.
    let got = wire_schema_version(bytes).unwrap_or(0);
    if got != T::SCHEMA_VERSION {
        return Err(SchemaError::Version {
            got,
            expected: T::SCHEMA_VERSION,
        });
    }
    Ok(())
}

macro_rules! impl_bus_payload {
    ($($ty:ty),* $(,)?) => {
        $(
            impl BusPayload for $ty {
                const SCHEMA_VERSION: u32 = <$ty>::SCHEMA_VERSION;
            }
        )*
    };
}

// Only payloads carried by value through the Zenoh reinterpret path
// implement this.  The heavy `FrameMsg` / `CropBatchMsg` are not `Pod`
// (they are written via raw `loan_uninit` slots, never reinterpreted from a
// byte buffer) and the bridge does not route them, so they are excluded.
impl_bus_payload!(
    super::CriticalEventMsg,
    super::DetectionMsg,
    super::PoseMsg,
    super::SegmentMsg,
    super::PulseSnapshotMsg,
    super::ConfigUpdateMsg,
    super::PerceptionSpecMsg,
    super::VlmSpatialMsg,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload::DetectionMsg;

    #[test]
    fn check_schema_accepts_a_current_payload() {
        let msg = DetectionMsg::default();
        let bytes = bytemuck::bytes_of(&msg);
        assert_eq!(check_schema::<DetectionMsg>(bytes), Ok(()));
    }

    #[test]
    fn check_schema_rejects_size_mismatch() {
        let short = [0u8; 8];
        assert_eq!(
            check_schema::<DetectionMsg>(&short),
            Err(SchemaError::Size {
                got: 8,
                expected: core::mem::size_of::<DetectionMsg>(),
            })
        );
    }

    #[test]
    fn check_schema_rejects_version_mismatch() {
        let mut msg = DetectionMsg::default();
        let bump = DetectionMsg::SCHEMA_VERSION + 7;
        msg.schema_version = bump;
        let bytes = bytemuck::bytes_of(&msg);
        assert_eq!(
            check_schema::<DetectionMsg>(bytes),
            Err(SchemaError::Version {
                got: bump,
                expected: DetectionMsg::SCHEMA_VERSION,
            })
        );
    }

    #[test]
    fn wire_schema_version_reads_leading_field() {
        let msg = DetectionMsg::default();
        let bytes = bytemuck::bytes_of(&msg);
        assert_eq!(
            wire_schema_version(bytes),
            Some(DetectionMsg::SCHEMA_VERSION)
        );
        assert_eq!(wire_schema_version(&[0u8; 3]), None);
    }
}
