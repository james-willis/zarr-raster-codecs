//! `imagecodecs_lerc`: LERC tiles (TIFF Compression 34887, MRF `.lrc`),
//! array to bytes, decode only. Decoding is async-tiff's `LercDecoder`,
//! which wraps Esri's LERC library.

use std::num::NonZeroU64;
use std::sync::Arc;

use std::io::Read;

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
    chunk_bytes, decode_only, guarded, no_partial_decode, no_partial_encode, one_thread,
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

/// The LERC blob in a chunk: the chunk itself, or its deflate or zstd
/// wrapper undone, reading at most `limit` bytes.
fn unwrap_blob<'a>(
    chunk: &'a [u8],
    limit: usize,
) -> Result<std::borrow::Cow<'a, [u8]>, CodecError> {
    let error = |e: std::io::Error| CodecError::Other(format!("imagecodecs_lerc: {e}"));
    let mut blob = Vec::new();
    if chunk.starts_with(b"Lerc2 ") || chunk.starts_with(b"CntZImage ") {
        return Ok(chunk.into());
    } else if chunk.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        zstd::stream::read::Decoder::new(chunk)
            .map_err(error)?
            .take(limit as u64 + 1)
            .read_to_end(&mut blob)
            .map_err(error)?;
    } else {
        flate2::read::ZlibDecoder::new(chunk)
            .take(limit as u64 + 1)
            .read_to_end(&mut blob)
            .map_err(error)?;
    }
    if blob.len() > limit {
        return Err(CodecError::Other(format!(
            "imagecodecs_lerc: the wrapped blob is larger than {limit} bytes"
        )));
    }
    Ok(blob.into())
}

/// LERC's code for a Zarr data type (`lerc::LercDataType::LERC_TYPE`).
fn lerc_type(data_type: &DataType) -> Option<u32> {
    use zarrs::array::data_type as dt;
    [
        (dt::int8(), 0),
        (dt::uint8(), 1),
        (dt::int16(), 2),
        (dt::uint16(), 3),
        (dt::int32(), 4),
        (dt::uint32(), 5),
        (dt::float32(), 6),
        (dt::float64(), 7),
    ]
    .into_iter()
    .find(|(t, _)| t == data_type)
    .map(|(_, code)| code)
}

fn decode_as<T: lerc::LercDataType + bytemuck::Pod>(
    blob: &[u8],
    info: &lerc::BlobInfo,
) -> Result<Vec<u8>, CodecError> {
    let (values, _mask) = lerc::decode::<T>(
        blob,
        info.width as usize,
        info.height as usize,
        info.depth as usize,
        info.bands as usize,
        info.masks as usize,
    )
    .map_err(|e| CodecError::Other(format!("imagecodecs_lerc: {e}")))?;
    Ok(bytemuck::cast_slice(&values).to_vec())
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
        let code = lerc_type(data_type).ok_or_else(|| {
            CodecError::Other(format!("imagecodecs_lerc cannot decode {data_type:?}"))
        })?;
        let size = data_type
            .fixed_size()
            .expect("LERC types have a fixed size");
        let expected = chunk_bytes("imagecodecs_lerc", shape, size)?;
        // A LERC blob is at most a little larger than its pixels.
        let blob = unwrap_blob(&bytes, expected.saturating_mul(2).saturating_add(1 << 16))?;
        let decoded = guarded("imagecodecs_lerc", || {
            let info = lerc::get_blob_info(&blob)
                .map_err(|e| CodecError::Other(format!("imagecodecs_lerc: {e}")))?;
            if info.data_type != code {
                return Err(CodecError::Other(format!(
                    "imagecodecs_lerc: the blob holds LERC type {}, the chunk is {data_type:?}",
                    info.data_type
                )));
            }
            // The blob is [bands, height, width, depth], unit axes dropped;
            // the chunk must be the same up to unit axes.
            let squeeze =
                |dims: &[u64]| dims.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
            let blob_shape = [info.bands, info.height, info.width, info.depth].map(u64::from);
            let chunk_shape: Vec<u64> = shape.iter().map(|d| d.get()).collect();
            if squeeze(&blob_shape) != squeeze(&chunk_shape) {
                return Err(CodecError::Other(format!(
                    "imagecodecs_lerc: a blob of [bands, y, x, depth] {blob_shape:?} does not fit chunk shape {chunk_shape:?}"
                )));
            }
            match code {
                0 => decode_as::<i8>(&blob, &info),
                1 => decode_as::<u8>(&blob, &info),
                2 => decode_as::<i16>(&blob, &info),
                3 => decode_as::<u16>(&blob, &info),
                4 => decode_as::<i32>(&blob, &info),
                5 => decode_as::<u32>(&blob, &info),
                6 => decode_as::<f32>(&blob, &info),
                _ => decode_as::<f64>(&blob, &info),
            }
        })?;
        if decoded.len() != expected {
            return Err(CodecError::Other(format!(
                "imagecodecs_lerc decoded {} bytes, but the chunk holds {expected}",
                decoded.len()
            )));
        }
        Ok(ArrayBytes::from(decoded))
    }
}
