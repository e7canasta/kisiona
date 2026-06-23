//! Typed publisher wrapper.

use crate::error::ManaBusError;
use core::fmt::Debug;
use core::mem::MaybeUninit;
use iceoryx2::port::publisher::Publisher as IoxPublisher;
use iceoryx2::prelude::ipc;
use iceoryx2::sample_mut::SampleMut;
use iceoryx2::sample_mut_uninit::SampleMutUninit;

/// A typed publisher.  Owns one iceoryx2 publisher port and binds it to
/// the payload type `T`.
pub struct Publisher<T: Default + Debug + Copy + 'static> {
    inner: IoxPublisher<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Publisher<T> {
    pub(crate) fn new(inner: IoxPublisher<ipc::Service, T, ()>) -> Self {
        Self { inner }
    }

    /// Loan a slot from shared memory.  The returned [`Loan`] is filled
    /// in place via [`Loan::write`] and dispatched with [`Loan::send`].
    ///
    /// Internally this initialises the slot with `T::default()` — fine
    /// for small payloads but expensive (a stack temporary of size `T`)
    /// for multi-megabyte messages.  Prefer [`Self::loan_uninit`] for
    /// large `repr(C)` types like `FrameMsg` or `CropBatchMsg`.
    pub fn loan(&self) -> Result<Loan<T>, ManaBusError> {
        let sample = self
            .inner
            .loan()
            .map_err(|e| ManaBusError::Loan(e.to_string()))?;
        Ok(Loan { sample })
    }

    /// Loan an uninitialised slot — caller is responsible for writing
    /// every field before [`LoanUninit::assume_init`].  Avoids the
    /// stack-sized copy of `T::default()` that [`Self::loan`] performs;
    /// required for payloads larger than the thread stack (~2 MB).
    pub fn loan_uninit(&self) -> Result<LoanUninit<T>, ManaBusError> {
        let sample = self
            .inner
            .loan_uninit()
            .map_err(|e| ManaBusError::Loan(e.to_string()))?;
        Ok(LoanUninit { sample })
    }

    /// Shorthand: loan, copy the payload in, and send.  One allocation
    /// happens inside iceoryx2 (the SHM chunk) — no Rust-heap copies.
    pub fn send(&self, value: T) -> Result<(), ManaBusError> {
        let mut loan = self.loan()?;
        loan.write(value);
        loan.send()
    }
}

/// A pending publish — write into the SHM slot, then send.
///
/// Dropping the loan without sending releases the slot.  This mirrors
/// the iceoryx2 sample lifecycle directly.
pub struct Loan<T: Default + Debug + Copy + 'static> {
    sample: SampleMut<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Loan<T> {
    /// Overwrite the payload slot.
    pub fn write(&mut self, value: T) {
        *self.sample.payload_mut() = value;
    }

    /// Mutable view of the payload slot for in-place editing — useful
    /// when constructing a large `repr(C)` struct field by field.
    pub fn payload_mut(&mut self) -> &mut T {
        self.sample.payload_mut()
    }

    /// Dispatch the slot to subscribers.
    pub fn send(self) -> Result<(), ManaBusError> {
        self.sample
            .send()
            .map(|_| ())
            .map_err(|e| ManaBusError::Send(e.to_string()))
    }
}

/// An uninitialised pending publish.  The caller writes the SHM slot
/// directly via [`Self::payload_mut`] (a `&mut MaybeUninit<T>`) and then
/// calls [`Self::assume_init`] once every byte of the payload has been
/// set.  Used for large `repr(C)` payloads that would overflow the
/// thread stack if constructed via `T::default()`.
pub struct LoanUninit<T: Default + Debug + Copy + 'static> {
    sample: SampleMutUninit<ipc::Service, MaybeUninit<T>, ()>,
}

impl<T: Default + Debug + Copy + 'static> LoanUninit<T> {
    /// Mutable view of the uninitialised payload slot.  Write every
    /// byte before calling [`Self::assume_init`].
    pub fn payload_mut(&mut self) -> &mut MaybeUninit<T> {
        self.sample.payload_mut()
    }

    /// Claim that the slot is fully initialised and convert into a
    /// regular [`Loan`] that can be [`Loan::send`]‐ed.
    ///
    /// # Safety
    ///
    /// Caller must have written every byte of the payload via
    /// [`Self::payload_mut`].  For `repr(C)` types whose fields are
    /// `Copy` primitives, writing each field individually is enough.
    pub unsafe fn assume_init(self) -> Loan<T> {
        Loan {
            sample: self.sample.assume_init(),
        }
    }
}
