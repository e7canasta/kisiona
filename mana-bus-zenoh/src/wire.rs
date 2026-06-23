//! Wire format for samples carried over Zenoh.
//!
//! mana-bus payloads are `#[repr(C)] Copy` already — they're wire-format
//! stable.  The Zenoh layer wraps them with an 8-byte [`Header`]:
//!
//! ```text
//! +--------+--------+--------+--------+--------+--------+--------+--------+
//! | 'M'    | 'B'    | 'O'    | 'X'    | kind   |       padding         |
//! +--------+--------+--------+--------+--------+--------+--------+--------+
//! ```
//!
//! The magic prefix lets the bridge ignore other traffic that might land
//! on the same Zenoh key by mistake.  The `kind` byte gates which
//! payload type to decode on the ingress side.

use std::convert::TryFrom;

/// 4-byte magic prefix — ASCII `"MBOX"` little-endian.
pub const MAGIC: u32 = u32::from_le_bytes(*b"MBOX");

/// Discriminant for which mana-bus payload type follows the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum KindCode {
    /// `CriticalEventMsg`.
    Events = 0,
    /// `DetectionMsg`.
    Detections = 1,
    /// `PoseMsg`.
    Poses = 2,
    /// `PulseSnapshotMsg`.
    Pulse = 3,
    /// `FrameMsg` (heavy, gated by `frames` feature).
    Frames = 4,
    /// `CropBatchMsg` (heavy, gated by `crops` feature).
    Crops = 5,
    /// `SegmentMsg`.
    Segments = 6,
}

impl KindCode {
    /// Path segment used in `mana/<kind>/<node>` topic names.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Events => "events",
            Self::Detections => "detections",
            Self::Poses => "poses",
            Self::Pulse => "pulse",
            Self::Frames => "frames",
            Self::Crops => "crops",
            Self::Segments => "segments",
        }
    }

    /// Inverse of [`Self::as_str`] — returns `None` for unknown segments.
    pub fn from_wire_str(s: &str) -> Option<Self> {
        match s {
            "events" => Some(Self::Events),
            "detections" => Some(Self::Detections),
            "poses" => Some(Self::Poses),
            "pulse" => Some(Self::Pulse),
            "frames" => Some(Self::Frames),
            "crops" => Some(Self::Crops),
            "segments" => Some(Self::Segments),
            _ => None,
        }
    }
}

impl TryFrom<u8> for KindCode {
    type Error = WireError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Events),
            1 => Ok(Self::Detections),
            2 => Ok(Self::Poses),
            3 => Ok(Self::Pulse),
            4 => Ok(Self::Frames),
            5 => Ok(Self::Crops),
            6 => Ok(Self::Segments),
            _ => Err(WireError::UnknownKind(v)),
        }
    }
}

/// Errors raised by [`Header::decode`].
#[derive(Debug, thiserror::Error)]
pub enum WireError {
    /// Bytes shorter than the header itself.
    #[error("buffer too short ({0} < 8)")]
    TooShort(usize),
    /// Magic prefix mismatch — not a `mana-bus-zenoh` payload.
    #[error("magic mismatch (got 0x{0:08x}, expected 0x{MAGIC:08x})")]
    BadMagic(u32),
    /// Unknown `kind` byte.
    #[error("unknown kind byte 0x{0:02x}")]
    UnknownKind(u8),
}

/// 8-byte on-the-wire framing header.
///
/// Layout (little-endian):
///
/// ```text
/// +--------+--------+--------+--------+--------+--------+--------+--------+
/// | magic (4 bytes)            | kind   | seq (2 bytes, LE)   | pad    |
/// +--------+--------+--------+--------+--------+--------+--------+--------+
/// ```
///
/// `seq` is a monotonic counter per `(kind, node_id)` that is incremented
/// by the bridge on egress.  Consumers can detect dropped frames by
/// comparing consecutive sequence numbers.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Always [`MAGIC`].
    pub magic: u32,
    /// [`KindCode`] discriminant as a single byte.
    pub kind: u8,
    /// Monotonic sequence number per `(kind, node_id)`.
    pub seq: u16,
    /// Reserved.  Always zero in v1.
    pub _pad: u8,
}

impl Header {
    /// Build a header for `kind` with the given sequence number.
    pub fn new(kind: KindCode, seq: u16) -> Self {
        Self {
            magic: MAGIC,
            kind: kind as u8,
            seq,
            _pad: 0,
        }
    }

    /// Build a header without a sequence number (seq = 0).
    /// Useful for tests that don't track sequence numbers.
    pub fn new_v1(kind: KindCode) -> Self {
        Self::new(kind, 0)
    }

    /// Serialise `payload` into a `[header || payload_bytes]` buffer.
    pub fn encode(kind: KindCode, seq: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.push(kind as u8);
        out.extend_from_slice(&seq.to_le_bytes());
        out.push(0u8);
        out.extend_from_slice(payload);
        out
    }

    /// Serialise without sequence number (seq = 0).  Backward-compatible
    /// helper for call sites that don't track sequence numbers.
    pub fn encode_v1(kind: KindCode, payload: &[u8]) -> Vec<u8> {
        Self::encode(kind, 0, payload)
    }

    /// Parse `bytes` and return `(kind, seq, &payload_bytes)` on success.
    pub fn decode(bytes: &[u8]) -> Result<(KindCode, u16, &[u8]), WireError> {
        if bytes.len() < 8 {
            return Err(WireError::TooShort(bytes.len()));
        }
        let magic = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        if magic != MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let kind = KindCode::try_from(bytes[4])?;
        let seq = u16::from_le_bytes(bytes[5..7].try_into().unwrap());
        Ok((kind, seq, &bytes[8..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_payload() {
        let payload = b"hello world";
        let buf = Header::encode(KindCode::Events, 42, payload);
        assert_eq!(buf.len(), 8 + payload.len());
        let (kind, seq, body) = Header::decode(&buf).unwrap();
        assert_eq!(kind, KindCode::Events);
        assert_eq!(seq, 42);
        assert_eq!(body, payload);
    }

    #[test]
    fn encode_v1_roundtrip() {
        let payload = b"legacy";
        let buf = Header::encode_v1(KindCode::Detections, payload);
        let (kind, seq, body) = Header::decode(&buf).unwrap();
        assert_eq!(kind, KindCode::Detections);
        assert_eq!(seq, 0);
        assert_eq!(body, payload);
    }

    #[test]
    fn seq_wraps_u16() {
        let payload = b"wrap";
        let buf = Header::encode(KindCode::Events, u16::MAX, payload);
        let (_, seq, _) = Header::decode(&buf).unwrap();
        assert_eq!(seq, u16::MAX);
    }

    #[test]
    fn rejects_short_buffer() {
        assert!(matches!(
            Header::decode(&[1, 2, 3]),
            Err(WireError::TooShort(3))
        ));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut buf = Header::encode_v1(KindCode::Events, b"x");
        buf[0] = 0;
        assert!(matches!(Header::decode(&buf), Err(WireError::BadMagic(_))));
    }

    #[test]
    fn rejects_unknown_kind() {
        let mut buf = Header::encode_v1(KindCode::Events, b"");
        buf[4] = 0xFE;
        assert!(matches!(
            Header::decode(&buf),
            Err(WireError::UnknownKind(0xFE))
        ));
    }

    #[test]
    fn kind_str_roundtrip() {
        for k in [
            KindCode::Events,
            KindCode::Detections,
            KindCode::Poses,
            KindCode::Pulse,
            KindCode::Frames,
            KindCode::Crops,
            KindCode::Segments,
        ] {
            assert_eq!(KindCode::from_wire_str(k.as_str()), Some(k));
        }
    }

    #[test]
    fn unknown_segment_returns_none() {
        assert_eq!(KindCode::from_wire_str("control"), None);
        assert_eq!(KindCode::from_wire_str(""), None);
    }

    #[test]
    fn segments_payload_roundtrip_preserves_kind_and_size() {
        let payload = mana_bus::payload::SegmentMsg::default();
        let bytes = bytemuck::bytes_of(&payload);
        let buf = Header::encode_v1(KindCode::Segments, bytes);
        let (kind, _seq, body) = Header::decode(&buf).unwrap();

        assert_eq!(kind, KindCode::Segments);
        assert_eq!(
            body.len(),
            std::mem::size_of::<mana_bus::payload::SegmentMsg>()
        );
    }
}
