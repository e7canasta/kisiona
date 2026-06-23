//! Round-trip a `PoseMsg` through iceoryx2.

use mana_bus::payload::{PoseDetection, PoseKeypoint, PoseMsg};
use mana_bus::{Node, Topic};
use std::time::{Duration, Instant};

#[test]
fn pose_msg_roundtrip() {
    let node = match Node::current() {
        Ok(node) => node,
        Err(error) => {
            eprintln!("skipping: iceoryx2 unavailable in test env: {error}");
            return;
        }
    };
    let topic_name = format!("test_pose_roundtrip_{}", std::process::id());
    let topic: Topic<PoseMsg> = Topic::poses(&topic_name);
    let publisher = match node.publisher(&topic) {
        Ok(publisher) => publisher,
        Err(error) => {
            eprintln!("skipping: publisher create failed: {error}");
            return;
        }
    };
    let subscriber = node.subscriber(&topic).expect("subscriber create");

    let mut msg = PoseMsg {
        frame_index: 42,
        timestamp_ns: 123_456,
        frame_w: 1920,
        frame_h: 1080,
        count: 1,
        ..Default::default()
    };
    msg.poses[0] = PoseDetection {
        class_id: 0,
        _pad: [0; 2],
        confidence: 0.91,
        bbox: [10.0, 20.0, 300.0, 400.0],
        keypoints: [PoseKeypoint {
            x: 12.0,
            y: 34.0,
            confidence: 0.07,
        }; 17],
    };
    publisher.send(msg).expect("send");

    let deadline = Instant::now() + Duration::from_secs(2);
    let received = loop {
        if let Some(sample) = subscriber.try_receive().expect("receive") {
            break sample;
        }
        assert!(Instant::now() < deadline, "timed out waiting for PoseMsg");
        std::thread::sleep(Duration::from_millis(20));
    };

    assert_eq!(received.schema_version, PoseMsg::SCHEMA_VERSION);
    assert_eq!(received.frame_index, 42);
    assert_eq!(received.count, 1);
    assert_eq!(received.as_slice()[0], msg.poses[0]);
}
