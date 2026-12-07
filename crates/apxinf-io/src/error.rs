//! Error and round-status types. Pure data; no native dependency.

use core::fmt;

/// Failure of a submit, a lease, a device step, or an engine constructor. A
/// non-`Complete` load is `Device` and sticks until [`crate::Engine::reset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoError {
    /// No native feature, off macOS aarch64, or no Metal device.
    Unavailable,
    /// File handle or queue creation failed.
    Open(String),
    /// Out of file, destination beyond the slot, overlapping destinations, too
    /// many loads, or a page table larger than the slot.
    InvalidExtent(String),
    /// An IO command buffer reported `Error`. Sticky.
    Device(String),
    /// The load was cancelled (best-effort `tryCancel`, `cancel`, or drop).
    Cancelled,
    /// Shape mismatch at a boundary, such as a slot too small for the page
    /// table or a device source bound twice.
    Config(String),
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IoError::Unavailable => write!(f, "apxinf-io: native I/O unavailable"),
            IoError::Open(m) => write!(f, "apxinf-io: open failed: {m}"),
            IoError::InvalidExtent(m) => write!(f, "apxinf-io: invalid extent: {m}"),
            IoError::Device(m) => write!(f, "apxinf-io: device error: {m}"),
            IoError::Cancelled => write!(f, "apxinf-io: cancelled"),
            IoError::Config(m) => write!(f, "apxinf-io: config error: {m}"),
        }
    }
}

impl std::error::Error for IoError {}

/// Terminal state of one lease's IO. `Pending` means still in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundStatus {
    Pending,
    Complete,
    Cancelled,
    Failed,
}

impl RoundStatus {
    pub(crate) fn from_code(code: i32) -> Option<RoundStatus> {
        match code {
            0 => Some(RoundStatus::Pending),
            1 => Some(RoundStatus::Complete),
            2 => Some(RoundStatus::Cancelled),
            3 => Some(RoundStatus::Failed),
            _ => None,
        }
    }
}
