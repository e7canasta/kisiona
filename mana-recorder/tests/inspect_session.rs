use mana_recorder::inspect::inspect;
use mana_recorder::jsonl::EventRecord;
use mana_recorder::session::Session;
use std::io::Write;
use tempfile::TempDir;

#[test]
fn inspect_empty_session_returns_zero_totals() {
    let tmp = TempDir::new().unwrap();
    let mut s = Session::create(tmp.path(), Some("empty")).unwrap();
    s.close().unwrap();
    let r = inspect(&s.dir).unwrap();
    assert_eq!(r.total_records, 0);
    assert_eq!(r.total_size_bytes, 0);
    assert!(r.topics.is_empty());
}

#[test]
fn inspect_counts_jsonl_lines() {
    let tmp = TempDir::new().unwrap();
    let mut s = Session::create(tmp.path(), Some("populated")).unwrap();
    let file_name = "events_cam_north.jsonl";
    s.register_topic("events", "cam_north", file_name);
    {
        let path = s.dir.join(file_name);
        let mut f = std::fs::File::create(&path).unwrap();
        for i in 0..3 {
            let rec = EventRecord {
                v: 1,
                ts_ns: 1_000 + i,
                level: "info".into(),
                source: "test".into(),
                message: format!("line {i}"),
            };
            let line = serde_json::to_string(&rec).unwrap();
            writeln!(f, "{line}").unwrap();
        }
    }
    s.close().unwrap();
    let r = inspect(&s.dir).unwrap();
    assert_eq!(r.total_records, 3);
    assert_eq!(r.topics.len(), 1);
    assert_eq!(r.topics[0].records, 3);
    assert!(r.topics[0].size_bytes.unwrap() > 0);
}
