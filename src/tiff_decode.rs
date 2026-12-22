//! Shared plumbing for codecs that call one of async-tiff's tile decoders.

#[cfg(feature = "async-tiff")]
use std::num::NonZeroU64;

#[cfg(feature = "async-tiff")]
use async_tiff::decoder::Decoder;
#[cfg(feature = "async-tiff")]
use async_tiff::tags::PhotometricInterpretation;
#[cfg(feature = "async-tiff")]
use bytes::Bytes;
use zarrs::array::codec::api::{
    CodecError, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
};

/// The arguments of [`Decoder::decode_tile`] other than the bytes.
#[cfg(feature = "async-tiff")]
pub(crate) struct TileParameters<'a> {
    pub photometric: PhotometricInterpretation,
    pub jpeg_tables: Option<&'a [u8]>,
    pub lerc_parameters: Option<&'a [u32]>,
}

/// Run one async-tiff decoder on a chunk and check the decoded size.
///
/// async-tiff and the decoders under it may panic on corrupt input, so a
/// panic becomes an error.
#[cfg(feature = "async-tiff")]
pub(crate) fn decode_tile(
    codec: &str,
    decoder: &dyn Decoder,
    bytes: Vec<u8>,
    parameters: TileParameters,
    expected_len: usize,
) -> Result<Vec<u8>, CodecError> {
    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decoder.decode_tile(
            Bytes::from(bytes),
            parameters.photometric,
            parameters.jpeg_tables,
            // Only async-tiff's WebP decoder reads the sample count and bit depth.
            1,
            8,
            parameters.lerc_parameters,
        )
    }))
    .map_err(|_| CodecError::Other(format!("{codec} panicked decoding a chunk")))?
    .map_err(|e| CodecError::Other(format!("{codec}: {e}")))?;
    if decoded.len() != expected_len {
        return Err(CodecError::Other(format!(
            "{codec} decoded {} bytes, but the chunk holds {expected_len}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

#[cfg(feature = "async-tiff")]
pub(crate) fn chunk_bytes(shape: &[NonZeroU64], size: usize) -> usize {
    shape.iter().map(|d| d.get() as usize).product::<usize>() * size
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
