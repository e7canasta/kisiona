use mana_bus::payload::{CriticalEventMsg, Detection, DetectionMsg};
use mana_recorder::jsonl::{DetectionRecord, EventRecord};

#[test]
fn event_record_jsonl_roundtrip() {
    let msg = CriticalEventMsg::error("inference", "boom");
    let rec = EventRecord::from_payload(&msg);
    let line = serde_json::to_string(&rec).unwrap();
    let back: EventRecord = serde_json::from_str(&line).unwrap();
    assert_eq!(back.level, "error");
    assert_eq!(back.source, "inference");
    assert_eq!(back.message, "boom");
}

#[test]
fn detection_record_preserves_count_and_bbox() {
    let mut msg = DetectionMsg::default();
    msg.timestamp_ns = 1_234_567_890;
    msg.frame_index = 7;
    msg.frame_w = 640;
    msg.frame_h = 480;
    msg.detections[0] = Detection {
        class_id: 3,
        _pad: [0; 2],
        confidence: 0.91,
        bbox: [10.0, 20.0, 110.0, 220.0],
    };
    msg.detections[1] = Detection {
        class_id: 0,
        _pad: [0; 2],
        confidence: 0.55,
        bbox: [200.0, 50.0, 240.0, 90.0],
    };
    msg.count = 2;
    let rec = DetectionRecord::from_payload(&msg);
    let line = serde_json::to_string(&rec).unwrap();
    let back: DetectionRecord = serde_json::from_str(&line).unwrap();
    assert_eq!(back.frame_index, 7);
    assert_eq!(back.count, 2);
    assert_eq!(back.dets.len(), 2);
    assert_eq!(back.dets[0].class_id, 3);
    assert!((back.dets[0].conf - 0.91).abs() < 1e-6);
    assert_eq!(back.dets[1].bbox, [200.0, 50.0, 240.0, 90.0]);
}
