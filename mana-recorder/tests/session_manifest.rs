use mana_recorder::session::{Manifest, Session};
use tempfile::TempDir;

#[test]
fn session_create_writes_manifest_and_dir_exists() {
    let tmp = TempDir::new().unwrap();
    let s = Session::create(tmp.path(), Some("smoke")).unwrap();
    assert!(s.dir.exists(), "session dir should exist");
    let manifest_path = s.dir.join("manifest.toml");
    assert!(manifest_path.exists(), "manifest.toml should be written");

    let text = std::fs::read_to_string(&manifest_path).unwrap();
    let m: Manifest = Manifest::from_toml(&text).unwrap();
    assert_eq!(m.label.as_deref(), Some("smoke"));
    assert!(m.ended_at.is_none());
    assert!(m.topics.is_empty());
}

#[test]
fn close_writes_ended_at_and_topic_records() {
    let tmp = TempDir::new().unwrap();
    let mut s = Session::create(tmp.path(), None).unwrap();
    s.register_topic("events", "cam_north", "events_cam_north.jsonl");
    s.bump_records("events", "cam_north", 42);
    s.close().unwrap();

    let m = Manifest::read(&s.dir).unwrap();
    assert!(m.ended_at.is_some());
    assert_eq!(m.topics.len(), 1);
    assert_eq!(m.topics[0].kind, "events");
    assert_eq!(m.topics[0].node, "cam_north");
    assert_eq!(m.topics[0].records, 42);
}
