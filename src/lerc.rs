//! `imagecodecs_lerc`: LERC tiles (TIFF Compression 34887, MRF `.lrc`),
//! array to bytes, decode only. Decoding is async-tiff's `LercDecoder`,
//! which wraps Esri's LERC library.

use std::num::NonZeroU64;
use std::sync::Arc;

use async_tiff::decoder::LercDecoder;
use async_tiff::tags::PhotometricInterpretation;
use serde::{Deserialize, Serialize};
use zarrs::array::codec::api::{
    ArrayBytes, ArrayBytesRaw, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation,
    Codec, CodecError, CodecMetadataOptions, CodecOptions, CodecPluginV3, CodecTraits,
    CodecTraitsV3, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
};
use zarrs::array::{DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::Configuration;
use zarrs::plugin::{PluginCreateError, ZarrVersion};

use crate::tiff_decode::{
    chunk_bytes, decode_only, decode_tile, no_partial_decode, no_partial_encode, one_thread,
    TileParameters,
};

/// The configuration imagecodecs writes for `imagecodecs_lerc`. All of it
/// is encoder settings: decoding reads the blob's own header, and finds a
/// deflate or zstd wrapper by its magic bytes, as imagecodecs does.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LercConfiguration {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    version: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    planar: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compression: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compressionargs: Option<serde_json::Value>,
}

/// A LERC (v1 or v2) blob, optionally deflate- or zstd-wrapped, decoded to
/// the chunk's shape. The validity mask is discarded.
#[derive(Clone, Debug, Default)]
pub struct LercCodec {
    configuration: LercConfiguration,
}

zarrs_plugin::impl_extension_aliases!(LercCodec, v3: "imagecodecs_lerc");

inventory::submit! {
    CodecPluginV3::new::<LercCodec>()
}

impl CodecTraitsV3 for LercCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let configuration: LercConfiguration = match metadata.configuration() {
            Some(_) => metadata.to_typed_configuration()?,
            None => LercConfiguration::default(),
        };
        Ok(Codec::ArrayToBytes(Arc::new(Self { configuration })))
    }
}

impl CodecTraits for LercCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        // `None` would drop the codec from written metadata.
        match serde_json::to_value(&self.configuration) {
            Ok(serde_json::Value::Object(map)) => Some(map.into()),
            _ => unreachable!("a struct serialises to a JSON object"),
        }
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        no_partial_decode()
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        no_partial_encode()
    }
}

impl ArrayCodecTraits for LercCodec {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(one_thread())
    }
}

/// async-tiff's LercParameters for a blob: `[version, wrapper]`, where the
/// wrapper is 0 (none), 1 (deflate) or 2 (zstd).
fn lerc_parameters(bytes: &[u8]) -> [u32; 2] {
    let wrapper = if bytes.starts_with(b"Lerc2 ") || bytes.starts_with(b"CntZImage ") {
        0
    } else if bytes.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        2
    } else {
        1
    };
    [4, wrapper]
}

impl ArrayToBytesCodecTraits for LercCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
        _fill_value: &FillValue,
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::UnboundedSize)
    }

    fn encode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        Err(decode_only("imagecodecs_lerc"))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytesRaw<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let size = data_type.fixed_size().ok_or_else(|| {
            CodecError::Other(format!("imagecodecs_lerc cannot decode {data_type:?}"))
        })?;
        let parameters = lerc_parameters(&bytes);
        let decoded = decode_tile(
            "imagecodecs_lerc",
            &LercDecoder,
            bytes.into_owned(),
            TileParameters {
                photometric: PhotometricInterpretation::BlackIsZero,
                jpeg_tables: None,
                lerc_parameters: Some(&parameters),
            },
            chunk_bytes(shape, size),
        )?;
        Ok(ArrayBytes::from(decoded))
    }
}
