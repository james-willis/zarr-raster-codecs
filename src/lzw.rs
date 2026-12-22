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
        let mut decoded = Vec::with_capacity(decoded_representation.size().unwrap_or(0) as usize);
        let result = decoder.into_vec(&mut decoded).decode(&encoded_value);
        // GDAL and libtiff may end a strip without an end code; keep what decoded.
        if let Err(e) = result.status {
            return Err(CodecError::Other(format!("imagecodecs_lzw: {e}")));
        }
        Ok(decoded.into())
    }
}
