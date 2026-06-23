use crate::bus_bridge::CropBatchJob;
use mana_bus::payload::{CropBatchMsg, CropMeta, CROP_BYTES, CROP_H, CROP_W, MAX_CROPS};
use mana_bus::{Node, Topic};
use std::ptr::addr_of_mut;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::JoinHandle;
use tracing::{debug, warn};

/// Async publisher for per-detection crop batches.  Drop joins the worker.
pub struct CropPublisher {
    tx: Option<SyncSender<CropBatchJob>>,
    handle: Option<JoinHandle<()>>,
}

impl CropPublisher {
    /// Spawn a publisher for `mana/crops/{node_id}`.
    pub fn start(node_id: String, capacity: usize) -> Result<Self, mana_bus::ManaBusError> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<CropBatchJob>(capacity.max(1));
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(), mana_bus::ManaBusError>>(1);

        let handle = std::thread::Builder::new()
            .name("mana-bus-crops".into())
            .spawn(move || {
                let node = match Node::current() {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let topic: Topic<CropBatchMsg> = Topic::crops(&node_id);
                let publisher = match node.publisher(&topic) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));

                while let Ok(job) = rx.recv() {
                    if let Err(e) = publish_crop_job(&publisher, &job) {
                        warn!(error = %e, "crop publish failed");
                    }
                }
                debug!("crop publisher worker exiting");
            })
            .map_err(|e| {
                mana_bus::ManaBusError::PublisherCreate("mana-bus-crops".into(), e.to_string())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(mana_bus::ManaBusError::PublisherCreate(
                "mana-bus-crops".into(),
                "worker died before signalling".into(),
            )),
        }
    }

    /// Best-effort submit.
    pub fn try_send(&self, job: CropBatchJob) {
        if let Some(tx) = self.tx.as_ref() {
            match tx.try_send(job) {
                Ok(_) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    warn!("crop publisher channel closed");
                }
            }
        }
    }
}

impl Drop for CropPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            drop(tx);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn publish_crop_job(
    publisher: &mana_bus::Publisher<CropBatchMsg>,
    job: &CropBatchJob,
) -> Result<(), mana_bus::ManaBusError> {
    let mut loan = publisher.loan_uninit()?;
    let count = job.metas.len().min(MAX_CROPS);

    let sample = unsafe {
        let slot = loan.payload_mut().as_mut_ptr();
        addr_of_mut!((*slot).schema_version).write(CropBatchMsg::SCHEMA_VERSION);
        addr_of_mut!((*slot).frame_index).write(job.frame_index);
        addr_of_mut!((*slot).timestamp_ns).write(job.timestamp_ns);
        addr_of_mut!((*slot).frame_w).write(job.frame_w);
        addr_of_mut!((*slot).frame_h).write(job.frame_h);
        addr_of_mut!((*slot).count).write(count as u32);
        addr_of_mut!((*slot).crop_w).write(CROP_W);
        addr_of_mut!((*slot).crop_h).write(CROP_H);
        addr_of_mut!((*slot).pixel_format).write(0);
        addr_of_mut!((*slot)._pad).write([0; 7]);

        let metas_ptr = addr_of_mut!((*slot).metas) as *mut CropMeta;
        for i in 0..MAX_CROPS {
            let meta = if i < count {
                job.metas[i]
            } else {
                CropMeta::default()
            };
            metas_ptr.add(i).write(meta);
        }

        let data_ptr = addr_of_mut!((*slot).data) as *mut u8;
        let copy_len = (count * CROP_BYTES).min(job.bytes.len());
        std::ptr::copy_nonoverlapping(job.bytes.as_ptr(), data_ptr, copy_len);
        let total = MAX_CROPS * CROP_BYTES;
        if copy_len < total {
            std::ptr::write_bytes(data_ptr.add(copy_len), 0, total - copy_len);
        }

        loan.assume_init()
    };
    sample.send()
}
