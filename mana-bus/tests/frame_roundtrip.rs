//! Round-trip a `FrameMsg` through iceoryx2 between two threads of the
//! same process and check bit-equality of the payload.
//!
//! Skipped automatically if shared-memory creation fails (CI containers
//! without `/dev/shm` write access).
//!
//! Uses [`Publisher::loan_uninit`] because a stack-instantiated
//! `FrameMsg::default()` (6.2 MB) blows the thread stack.

#![cfg(feature = "frames")]

use mana_bus::payload::{FrameMsg, FRAME_MAX_BYTES};
use mana_bus::{Node, Topic};
use std::ptr::addr_of_mut;
use std::time::{Duration, Instant};

#[test]
fn frame_msg_roundtrip() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();

    let node = match Node::current() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: iceoryx2 unavailable in test env: {e}");
            return;
        }
    };

    let topic: Topic<FrameMsg> = Topic::frames("test_roundtrip_frame");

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

    let w: u32 = 640;
    let h: u32 = 480;
    let stride = w * 3;
    let bytes_used = (stride * h) as usize;
    assert!(bytes_used <= FRAME_MAX_BYTES);

    let mut loan = publisher.loan_uninit().expect("loan_uninit slot");
    unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        addr_of_mut!((*slot).schema_version).write(FrameMsg::SCHEMA_VERSION);
        addr_of_mut!((*slot).frame_index).write(7);
        addr_of_mut!((*slot).timestamp_ns).write(1_234_567_890);
        addr_of_mut!((*slot).w).write(w);
        addr_of_mut!((*slot).h).write(h);
        addr_of_mut!((*slot).stride).write(stride);
        addr_of_mut!((*slot).bytes_used).write(bytes_used as u32);
        addr_of_mut!((*slot).pixel_format).write(0);
        addr_of_mut!((*slot)._pad).write([0; 7]);

        // Initialise the entire buf (subscriber will read past bytes_used
        // is undefined; we make the test deterministic).
        let buf_ptr = addr_of_mut!((*slot).buf) as *mut u8;
        std::ptr::write_bytes(buf_ptr, 0, FRAME_MAX_BYTES);
        for i in 0..bytes_used {
            buf_ptr.add(i).write((i & 0xff) as u8);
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
            panic!("timed out waiting for FrameMsg");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    assert_eq!(received.schema_version, FrameMsg::SCHEMA_VERSION);
    assert_eq!(received.frame_index, 7);
    assert_eq!(received.timestamp_ns, 1_234_567_890);
    assert_eq!(received.w, w);
    assert_eq!(received.h, h);
    assert_eq!(received.stride, stride);
    assert_eq!(received.bytes_used as usize, bytes_used);

    for i in 0..bytes_used {
        assert_eq!(
            received.buf[i],
            (i & 0xff) as u8,
            "byte mismatch at offset {i}"
        );
    }
}
