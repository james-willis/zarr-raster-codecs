//! Plumbing shared by the decode-only codecs.

use std::num::NonZeroU64;

use zarrs::array::codec::api::{
    CodecError, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
};

/// Run a third-party decoder, turning a panic on corrupt input into an error.
pub(crate) fn guarded<T>(
    codec: &str,
    decode: impl FnOnce() -> Result<T, CodecError>,
) -> Result<T, CodecError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode))
        .map_err(|_| CodecError::Other(format!("{codec} panicked decoding a chunk")))?
}

/// The bytes of a chunk of `shape` with elements of `size` bytes, or an
/// error if that overflows `usize`.
pub(crate) fn chunk_bytes(
    codec: &str,
    shape: &[NonZeroU64],
    size: usize,
) -> Result<usize, CodecError> {
    shape
        .iter()
        .try_fold(size, |n, d| {
            usize::try_from(d.get()).ok().and_then(|d| n.checked_mul(d))
        })
        .ok_or_else(|| CodecError::Other(format!("{codec}: chunk shape {shape:?} is too large")))
}

pub(crate) fn decode_only(codec: &str) -> CodecError {
    CodecError::Other(format!("{codec} only decodes; encoding is not supported"))
}

pub(crate) fn no_partial_decode() -> PartialDecoderCapability {
    PartialDecoderCapability {
        partial_read: false,
        partial_decode: false,
    }
}

pub(crate) fn no_partial_encode() -> PartialEncoderCapability {
    PartialEncoderCapability {
        partial_encode: false,
    }
}

pub(crate) fn one_thread() -> RecommendedConcurrency {
    RecommendedConcurrency::new_maximum(1)
}
