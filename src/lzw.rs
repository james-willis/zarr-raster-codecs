//! `imagecodecs_lzw`: TIFF LZW (Compression 5), bytes to bytes, decode only.

use std::sync::Arc;

use zarrs::array::codec::api::{
    ArrayBytesRaw, BytesRepresentation, BytesToBytesCodecTraits, Codec, CodecError,
    CodecMetadataOptions, CodecOptions, CodecPluginV3, CodecTraits, CodecTraitsV3,
    PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
};
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::{Configuration, EmptyConfiguration};
use zarrs::plugin::{PluginCreateError, ZarrVersion};

use crate::tiff_decode::{decode_only, no_partial_decode, no_partial_encode, one_thread};

/// TIFF LZW: MSB-first codes, 9 to 12 bits, early change.
///
/// This calls `weezl` with the settings async-tiff's `LZWDecoder` uses, but
/// directly: that decoder panics on corrupt data.
#[derive(Clone, Debug, Default)]
pub struct LzwCodec;

zarrs_plugin::impl_extension_aliases!(LzwCodec, v3: "imagecodecs_lzw");

inventory::submit! {
    CodecPluginV3::new::<LzwCodec>()
}

impl CodecTraitsV3 for LzwCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        if metadata.configuration().is_some() {
            let _: EmptyConfiguration = metadata.to_typed_configuration()?;
        }
        Ok(Codec::BytesToBytes(Arc::new(Self)))
    }
}

impl CodecTraits for LzwCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        // `None` would drop the codec from written metadata.
        Some(Configuration::default())
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        no_partial_decode()
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        no_partial_encode()
    }
}

impl BytesToBytesCodecTraits for LzwCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self as Arc<dyn BytesToBytesCodecTraits>
    }

    fn recommended_concurrency(
        &self,
        _decoded_representation: &BytesRepresentation,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(one_thread())
    }

    fn encoded_representation(
        &self,
        _decoded_representation: &BytesRepresentation,
    ) -> BytesRepresentation {
        BytesRepresentation::UnboundedSize
    }

    fn encode<'a>(
        &self,
        _decoded_value: ArrayBytesRaw<'a>,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        Err(decode_only("imagecodecs_lzw"))
    }

    fn decode<'a>(
        &self,
        encoded_value: ArrayBytesRaw<'a>,
        decoded_representation: &BytesRepresentation,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let mut decoder = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
        let error = |e| CodecError::Other(format!("imagecodecs_lzw: {e}"));
        let decoded = match decoded_representation {
            // Stop one byte past the chunk's size rather than inflating a
            // hostile stream in full.
            BytesRepresentation::FixedSize(size) => {
                let size = usize::try_from(*size).map_err(|_| {
                    CodecError::Other("imagecodecs_lzw: chunk too large".to_string())
                })?;
                let mut out = vec![0u8; size.saturating_add(1)];
                let (mut read, mut written) = (0, 0);
                loop {
                    let r = decoder.decode_bytes(&encoded_value[read..], &mut out[written..]);
                    read += r.consumed_in;
                    written += r.consumed_out;
                    match r.status.map_err(error)? {
                        // GDAL and libtiff may end a strip without an end
                        // code; keep what decoded.
                        weezl::LzwStatus::Done | weezl::LzwStatus::NoProgress => break,
                        weezl::LzwStatus::Ok if written == out.len() => break,
                        weezl::LzwStatus::Ok => {}
                    }
                }
                if written > size {
                    return Err(CodecError::Other(format!(
                        "imagecodecs_lzw: the stream decodes to more than the chunk's {size} bytes"
                    )));
                }
                out.truncate(written);
                out
            }
            _ => {
                let mut out = Vec::new();
                // GDAL and libtiff may end a strip without an end code; keep what decoded.
                decoder
                    .into_vec(&mut out)
                    .decode(&encoded_value)
                    .status
                    .map_err(error)?;
                out
            }
        };
        Ok(decoded.into())
    }
}
