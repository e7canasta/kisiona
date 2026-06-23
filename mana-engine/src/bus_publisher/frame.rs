use crate::bus_bridge::FrameJob;
use mana_bus::payload::{FrameMsg, FRAME_MAX_BYTES};
use mana_bus::{Node, Topic};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

/// Async publisher for raw RGB8 frames.  Drop joins the worker.
pub struct FramePublisher {
    tx: Option<SyncSender<FrameJob>>,
    handle: Option<JoinHandle<()>>,
}

impl FramePublisher {
    /// Spawn a publisher for `mana/frames/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<FrameJob>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-frames".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let topic: Topic<FrameMsg> = Topic::frames(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                while let Ok(job) = rx.recv() {
                    if let Err(e) = publish_frame_job(&publisher, &job) {
                        warn!(error = %e, "frame publish failed");
                    }
                }
                debug!("frame publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-frames".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-frames".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.  Drops the job if the worker queue is full —
    /// publishing must not back-pressure the inference path.
    pub fn try_send(&self, job: FrameJob) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(job) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("frame publisher channel closed");
                }
            }
        }
    }
}

impl Drop for FramePublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn publish_frame_job(
    publisher: &mana_bus::Publisher<FrameMsg>,
    job: &FrameJob,
) -> Result<(), mana_bus::ManaBusError> {
    let mut loan = publisher.loan_uninit()?;
    let n = job.bytes.len().min(FRAME_MAX_BYTES);
    let stride = job.w.saturating_mul(3);

    let sample = unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        std::ptr::addr_of_mut!((*slot).schema_version).write(FrameMsg::SCHEMA_VERSION);
        std::ptr::addr_of_mut!((*slot).frame_index).write(job.frame_index);
        std::ptr::addr_of_mut!((*slot).timestamp_ns).write(job.timestamp_ns);
        std::ptr::addr_of_mut!((*slot).w).write(job.w);
        std::ptr::addr_of_mut!((*slot).h).write(job.h);
        std::ptr::addr_of_mut!((*slot).stride).write(stride);
        std::ptr::addr_of_mut!((*slot).bytes_used).write(n as u32);
        std::ptr::addr_of_mut!((*slot).pixel_format).write(job.pixel_format);
        std::ptr::addr_of_mut!((*slot)._pad).write([0; 7]);

        let buf_ptr = std::ptr::addr_of_mut!((*slot).buf) as *mut u8;
        std::ptr::copy_nonoverlapping(job.bytes.as_ptr(), buf_ptr, n);
        if n < FRAME_MAX_BYTES {
            std::ptr::write_bytes(buf_ptr.add(n), 0, FRAME_MAX_BYTES - n);
        }
        loan.assume_init()
    };
    sample.send()
}
