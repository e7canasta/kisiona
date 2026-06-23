//! Criterion bench for the perception **seam** transport cost — both planes.
//!
//! The seam has two planes (see `mana_contracts::topics`):
//! - **Control**: the brain publishes a `PerceptionSpecMsg` to reconfigure the
//!   fabric's pipeline.  Rare — only on an FSM state change.
//! - **Data**: the fabric publishes detections into per-`(stream, model)`
//!   slots; the brain reads the freshest each scan tick, never blocking.
//!
//! The "el rey no se ahoga" premise rests on the data-plane read being **µs,
//! not ms**, and on it never blocking.  Inference latency is exactly what the
//! seam absorbs — the brain reads whatever has landed — so it is deliberately
//! **not** in any number here.
//!
//! In production the fabric and the brain are **separate processes on separate
//! cores**, so the honest end-to-end number crosses cores (cache coherency
//! traffic), not a single thread's L1.  `reconfigure_to_result_*` measures the
//! transport chain reconfigure → fabric produces → brain reads, same-core
//! (optimistic floor) and cross-core (faithful); the gap is the cost of
//! leaving the core.
//!
//! Run with `cargo bench -p mana-bus`.  Requires a working iceoryx2 runtime
//! (shared memory); in an environment without one the bus setup fails and the
//! bench aborts with a clear message rather than reporting a bogus number.

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use criterion::{criterion_group, criterion_main, Criterion};
use mana_bus::payload::{Cadence, DetectionMsg, PerceptionNode, PerceptionSpecMsg};
use mana_bus::{Node, Publisher, Subscriber, Topic};

/// Build a (publisher, subscriber) pair on a unique loopback topic so each
/// bench owns its own SHM service and they never cross-talk.
fn pair<T>(suffix: &str) -> (Publisher<T>, Subscriber<T>)
where
    T: Default + std::fmt::Debug + Copy + 'static,
{
    let node = Node::current().expect("iceoryx2 runtime unavailable — cannot bench the seam");
    let name = format!("bench_seam_{}_{}", suffix, std::process::id());
    let topic: Topic<T> = Topic::from_name(name);
    let publisher = node.publisher(&topic).expect("publisher create");
    let subscriber = node.subscriber(&topic).expect("subscriber create");
    (publisher, subscriber)
}

/// A representative detection result, built once so its `T::default()`
/// zero-fill (a large `[Detection; MAX_DETECTIONS]`) never lands inside a
/// timed loop and inflates the transport number.
fn sample_result() -> DetectionMsg {
    DetectionMsg {
        frame_index: 1,
        count: 0,
        ..Default::default()
    }
}

/// A representative one-node spec (the brain's desired perception state).
fn sample_spec() -> PerceptionSpecMsg {
    let node = PerceptionNode::new(
        "main",
        "person_detect_n_320",
        None,
        0,
        Cadence::OnFrameChange,
    );
    PerceptionSpecMsg::new(1, &[node])
}

/// Control plane: the brain reconfigures the fabric by publishing a spec.
/// Rare in practice (state changes only), but it is the cost of a reconfigure.
/// Drained each iteration so the queue stays healthy.
fn bench_spec_publish(c: &mut Criterion) {
    let (publisher, subscriber) = pair::<PerceptionSpecMsg>("spec");
    let spec = sample_spec();

    c.bench_function("spec_publish", |b| {
        b.iter(|| {
            publisher.send(black_box(spec)).expect("send spec");
            while subscriber.try_receive().expect("receive").is_some() {}
        });
    });
}

/// The single most frequent operation in the whole system: the scan loop polls
/// a detection slot and finds **nothing new** this tick.  The brain pays this
/// every tick whether or not a fresh detection has landed — it never blocks, it
/// just moves on.  This is the floor cost of the non-blocking design.
fn bench_detection_poll_empty(c: &mut Criterion) {
    let (_publisher, subscriber) = pair::<DetectionMsg>("poll_empty");

    c.bench_function("detection_poll_empty", |b| {
        b.iter(|| {
            let got = subscriber.try_receive().expect("receive");
            debug_assert!(got.is_none());
            black_box(got);
        });
    });
}

/// Optimistic floor: the whole causal chain on **one thread** — brain
/// reconfigures (publishes a spec), the fabric (loopback) takes it and
/// publishes a detection into the slot, the brain reads it.  Everything stays
/// in one core's caches, so this under-reports the production cost; it is the
/// lower bound, paired with the cross-core number below.
fn bench_reconfigure_to_result_same_core(c: &mut Criterion) {
    let (spec_pub, spec_sub) = pair::<PerceptionSpecMsg>("rt1_spec");
    let (res_pub, res_sub) = pair::<DetectionMsg>("rt1_res");
    let spec = sample_spec();
    let result = sample_result();

    c.bench_function("reconfigure_to_result_same_core", |b| {
        b.iter(|| {
            spec_pub.send(black_box(spec)).expect("send spec");
            let incoming = spec_sub.try_receive().expect("receive spec");
            black_box(incoming.is_some());
            res_pub.send(result).expect("send result");
            let out = res_sub.try_receive().expect("receive result");
            black_box(out.is_some());
        });
    });
}

/// The faithful number: the fabric runs on a **second thread** and busy-polls
/// its spec topic — exactly as the real fabric would.  The timed thread is the
/// brain: it publishes a spec and spins on the result slot until the fabric
/// thread answers with a detection.  This crosses cores, so it includes the
/// cache-coherency traffic the same-core bench hides.
///
/// iceoryx2 ports are `!Send` (each thread/process owns its own), so — as in
/// the real two-process deployment — the fabric opens its *own* ports inside
/// its thread; only the topic names cross the boundary.  A readiness barrier
/// ensures the fabric's subscriber is connected before the brain publishes.
fn bench_reconfigure_to_result_cross_core(c: &mut Criterion) {
    let suffix = format!("rt2_{}", std::process::id());
    let spec_name = format!("bench_seam_spec_{suffix}");
    let res_name = format!("bench_seam_res_{suffix}");
    let spec = sample_spec();

    let node = Node::current().expect("iceoryx2 runtime unavailable — cannot bench the seam");
    let spec_pub = node
        .publisher(&Topic::<PerceptionSpecMsg>::from_name(spec_name.clone()))
        .expect("brain spec publisher");
    let res_sub = node
        .subscriber(&Topic::<DetectionMsg>::from_name(res_name.clone()))
        .expect("brain result subscriber");

    let stop = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(AtomicBool::new(false));
    let fabric = {
        let (stop, ready) = (Arc::clone(&stop), Arc::clone(&ready));
        std::thread::spawn(move || {
            let node = Node::current().expect("fabric node");
            let spec_sub = node
                .subscriber(&Topic::<PerceptionSpecMsg>::from_name(spec_name))
                .expect("fabric spec subscriber");
            let res_pub = node
                .publisher(&Topic::<DetectionMsg>::from_name(res_name))
                .expect("fabric result publisher");
            let result = sample_result();
            ready.store(true, Ordering::Release);
            while !stop.load(Ordering::Relaxed) {
                match spec_sub.try_receive() {
                    Ok(Some(_spec)) => {
                        // Stands in for reconcile + decode + infer — the
                        // variable latency the seam exists to absorb is not
                        // modelled.
                        let _ = res_pub.send(result);
                    }
                    Ok(None) => std::hint::spin_loop(),
                    Err(_) => break,
                }
            }
        })
    };

    while !ready.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }

    c.bench_function("reconfigure_to_result_cross_core", |b| {
        b.iter(|| {
            spec_pub.send(black_box(spec)).expect("send spec");
            // Brain spins on its result slot — never blocks the scan loop.
            loop {
                if let Some(out) = res_sub.try_receive().expect("receive result") {
                    black_box(&*out);
                    break;
                }
                std::hint::spin_loop();
            }
        });
    });

    stop.store(true, Ordering::Relaxed);
    let _ = fabric.join();
}

criterion_group!(
    benches,
    bench_spec_publish,
    bench_detection_poll_empty,
    bench_reconfigure_to_result_same_core,
    bench_reconfigure_to_result_cross_core
);
criterion_main!(benches);
