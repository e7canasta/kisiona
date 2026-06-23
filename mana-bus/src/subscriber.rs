//! Typed subscriber wrapper.

use crate::error::ManaBusError;
use core::fmt::Debug;
use core::ops::Deref;
use iceoryx2::port::subscriber::Subscriber as IoxSubscriber;
use iceoryx2::prelude::ipc;
use iceoryx2::prelude::CallbackProgression;
use iceoryx2::sample::Sample as IoxSample;

/// A typed subscriber port.
pub struct Subscriber<T: Default + Debug + Copy + 'static> {
    inner: IoxSubscriber<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Subscriber<T> {
    pub(crate) fn new(inner: IoxSubscriber<ipc::Service, T, ()>) -> Self {
        Self { inner }
    }

    /// Try to take the next available sample.  Returns `Ok(None)` when
    /// the queue is empty.
    pub fn try_receive(&self) -> Result<Option<Sample<T>>, ManaBusError> {
        match self
            .inner
            .receive()
            .map_err(|e| ManaBusError::Receive(e.to_string()))?
        {
            Some(s) => Ok(Some(Sample { inner: s })),
            None => Ok(None),
        }
    }

    /// `true` when at least one sample is ready to be received.
    /// Useful for non-blocking drain loops.
    pub fn has_samples(&self) -> Result<bool, ManaBusError> {
        self.inner
            .has_samples()
            .map_err(|e| ManaBusError::Receive(e.to_string()))
    }

    /// Drain at most `max_batch` samples into `f`.  Returns the number
    /// of samples actually processed.  Does not block — returns 0 when
    /// the queue is empty.
    ///
    /// A budget prevents unbounded spinning when a producer saturates
    /// the bus (e.g. 30 fps × 256 detections = 7680 samples/burst).
    /// Callers that want to drain all samples in a single tick should
    /// pass a budget proportional to their expected burst size.
    pub fn drain<F>(&self, max_batch: usize, mut f: F) -> Result<usize, ManaBusError>
    where
        F: FnMut(&T) -> CallbackProgression,
    {
        let mut drained = 0;
        while drained < max_batch {
            match self.try_receive()? {
                Some(sample) => {
                    if matches!(f(&sample), CallbackProgression::Stop) {
                        break;
                    }
                    drained += 1;
                }
                None => break,
            }
        }
        Ok(drained)
    }
}

/// A received sample — borrowed view into the SHM slot owned by iceoryx2.
///
/// `Deref`s to `T`, so call sites can `&*sample` to get a `&T`.
pub struct Sample<T: Default + Debug + Copy + 'static> {
    inner: IoxSample<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Deref for Sample<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.inner.payload()
    }
}
