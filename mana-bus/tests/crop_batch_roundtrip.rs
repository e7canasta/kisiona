//! Round-trip a `CropBatchMsg` through iceoryx2 — verify metadata and
//! per-crop byte slices survive the SHM transit intact.
//!
//! Uses [`Publisher::loan_uninit`] to avoid materialising the 4.8 MB
//! default value on the thread stack.

#![cfg(feature = "crops")]

use mana_bus::payload::{CropBatchMsg, CropMeta, CROP_BYTES, CROP_H, CROP_W, MAX_CROPS};
use mana_bus::{Node, Topic};
use std::ptr::addr_of_mut;
use std::time::{Duration, Instant};

#[test]
fn crop_batch_msg_roundtrip() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();

    let node = match Node::current() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: iceoryx2 unavailable in test env: {e}");
            return;
        }
    };

    let topic: Topic<CropBatchMsg> = Topic::crops("test_roundtrip_crops");

    let publisher = match node.publisher(&topic) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("skipping: publisher create failed: {e}");
            return;
        }
    };
    let subscriber = node
        .subscriber(&topic)
        .expect("subscriber on same topic must succeed");

    let n_crops: u32 = 3;

    let mut loan = publisher.loan_uninit().expect("loan_uninit slot");
    unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        addr_of_mut!((*slot).schema_version).write(CropBatchMsg::SCHEMA_VERSION);
        addr_of_mut!((*slot).frame_index).write(42);
        addr_of_mut!((*slot).timestamp_ns).write(9_999);
        addr_of_mut!((*slot).frame_w).write(1920);
        addr_of_mut!((*slot).frame_h).write(1080);
        addr_of_mut!((*slot).count).write(n_crops);
        addr_of_mut!((*slot).crop_w).write(CROP_W);
        addr_of_mut!((*slot).crop_h).write(CROP_H);
        addr_of_mut!((*slot).pixel_format).write(0);
        addr_of_mut!((*slot)._pad).write([0; 7]);

        let metas_ptr = addr_of_mut!((*slot).metas) as *mut CropMeta;
        for i in 0..MAX_CROPS {
            if i < n_crops as usize {
                metas_ptr.add(i).write(CropMeta {
                    det_index: i as u16,
                    class_id: (10 + i) as u16,
                    confidence: 0.5 + i as f32 * 0.1,
                    src_bbox: [i as f32, i as f32 * 2.0, 100.0, 200.0],
                });
            } else {
                metas_ptr.add(i).write(CropMeta::default());
            }
        }

        let data_ptr = addr_of_mut!((*slot).data) as *mut u8;
        std::ptr::write_bytes(data_ptr, 0, MAX_CROPS * CROP_BYTES);
        for i in 0..n_crops as usize {
            let base = i * CROP_BYTES;
            for j in 0..CROP_BYTES {
                data_ptr.add(base + j).write(((i * 31 + j) & 0xff) as u8);
            }
        }

        loan.assume_init()
    }
    .send()
    .expect("send");

    let deadline = Instant::now() + Duration::from_secs(2);
    let received = loop {
        if let Some(sample) = subscriber.try_receive().expect("try_receive") {
            break sample;
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for CropBatchMsg");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    assert_eq!(received.schema_version, CropBatchMsg::SCHEMA_VERSION);
    assert_eq!(received.frame_index, 42);
    assert_eq!(received.timestamp_ns, 9_999);
    assert_eq!(received.frame_w, 1920);
    assert_eq!(received.frame_h, 1080);
    assert_eq!(received.count, n_crops);

    for i in 0..n_crops as usize {
        let meta = received.metas[i];
        assert_eq!(meta.det_index, i as u16);
        assert_eq!(meta.class_id, (10 + i) as u16);
        assert!((meta.confidence - (0.5 + i as f32 * 0.1)).abs() < 1e-6);
        assert_eq!(meta.src_bbox, [i as f32, i as f32 * 2.0, 100.0, 200.0]);

        let bytes = received.crop_bytes(i);
        assert_eq!(bytes.len(), CROP_BYTES);
        for (j, b) in bytes.iter().enumerate() {
            assert_eq!(
                *b,
                ((i * 31 + j) & 0xff) as u8,
                "byte mismatch crop={i} off={j}"
            );
        }
    }
}
