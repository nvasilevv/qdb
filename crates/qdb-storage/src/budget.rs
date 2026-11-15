//! A budget of memory for reads, shared by every reader of one store.

use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Read memory budget of stores that do not set one: 1 GiB.
pub const DEFAULT_READ_MEMORY: usize = 1 << 30;

/// Reservations are counted in units of this many bytes, so budgets of any size fit the
/// semaphore's permit count.
const UNIT: usize = 1 << 10;

/// How much memory reads of one store may hold beyond their results: segment objects being
/// downloaded or decoded, and decoded row slices a streaming read has fetched but not yet
/// handed on.
///
/// Downloads take up to half of it, through [`ReadBudget::reserve`]: a fetch reserves the
/// object's size before it starts and releases it once the object is decoded. Streaming reads
/// size their chunks of decoded slices from the other half. Concurrent reads of the store share
/// the download half.
#[derive(Debug, Clone)]
pub struct ReadBudget {
    bytes: usize,
    downloads: Arc<Semaphore>,
    download_units: u32,
}

/// Memory reserved by [`ReadBudget::reserve`], released when dropped.
#[derive(Debug)]
pub struct ReadReservation {
    _permit: OwnedSemaphorePermit,
}

impl ReadBudget {
    /// A budget of `bytes` (at least 2 KiB).
    pub fn new(bytes: usize) -> Self {
        let bytes = bytes.max(2 * UNIT);
        let download_units = u32::try_from(bytes / 2 / UNIT).unwrap_or(u32::MAX);
        Self {
            bytes,
            downloads: Arc::new(Semaphore::new(download_units as usize)),
            download_units,
        }
    }

    /// The whole budget in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Bytes that downloads in flight may hold at once.
    pub fn download_bytes(&self) -> usize {
        self.download_units as usize * UNIT
    }

    /// Wait until `bytes` of the download share are free and reserve them. A request larger
    /// than the whole share waits for all of it, so an oversized object is fetched alone rather
    /// than never. Waiters are served in order.
    pub async fn reserve(&self, bytes: usize) -> ReadReservation {
        let units = bytes.div_ceil(UNIT).clamp(1, self.download_units as usize) as u32;
        let permit = self
            .downloads
            .clone()
            .acquire_many_owned(units)
            .await
            .expect("the download semaphore is never closed");
        ReadReservation { _permit: permit }
    }
}

impl Default for ReadBudget {
    fn default() -> Self {
        Self::new(DEFAULT_READ_MEMORY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reservations_wait_for_the_download_share() {
        let budget = ReadBudget::new(8 * UNIT);
        assert_eq!(budget.download_bytes(), 4 * UNIT);
        let held = budget.reserve(3 * UNIT).await;
        let waiting = budget.reserve(2 * UNIT);
        tokio::pin!(waiting);
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        drop(held);
        let _ = waiting.await;
    }

    #[tokio::test]
    async fn an_oversized_reservation_takes_the_whole_share_instead_of_hanging() {
        let budget = ReadBudget::new(8 * UNIT);
        let held = budget.reserve(100 * UNIT).await;
        let waiting = budget.reserve(1);
        tokio::pin!(waiting);
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        drop(held);
        let _ = waiting.await;
    }
}
