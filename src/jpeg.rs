//! `imagecodecs_jpeg`: baseline JPEG tiles, including TIFF's shared
//! JPEGTables, array to bytes, decode only. Decoding is async-tiff's
//! `JPEGDecoder`.

use std::num::NonZeroU64;
use std::sync::Arc;

use async_tiff::decoder::JPEGDecoder;
use async_tiff::tags::PhotometricInterpretation;
use base64::Engine;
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

/// The configuration imagecodecs writes for `imagecodecs_jpeg`.
///
/// Decoding reads `tables`, `header` and `colorspace_jpeg`; the encoder
/// settings are accepted and kept so the metadata round-trips.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JpegConfiguration {
    /// Abbreviated table stream (TIFF JPEGTables), base64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tables: Option<String>,
    /// Bytes to put before each chunk, base64; an EOI marker goes after it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<String>,
    /// Colour space of the compressed data: a libjpeg name or `J_COLOR_SPACE` number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colorspace_jpeg: Option<serde_json::Value>,
    /// Colour space wanted after decoding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colorspace_data: Option<serde_json::Value>,
    #[serde(flatten)]
    encoder: EncoderSettings,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct EncoderSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bitspersample: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    iccprofile: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    subsampling: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    optimize: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    smoothing: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lossless: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    predictor: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fancyupsampling: Option<serde_json::Value>,
}

/// A JPEG tile decoded to `[y, x]` or `[y, x, components]` uint8.
#[derive(Clone, Debug)]
pub struct JpegCodec {
    configuration: JpegConfiguration,
    tables: Option<Vec<u8>>,
    header: Option<Vec<u8>>,
    colorspace: Option<ColorSpace>,
}

/// libjpeg's `J_COLOR_SPACE`, the values imagecodecs accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorSpace {
    Grayscale,
    Rgb,
    YCbCr,
    Cmyk,
}

impl ColorSpace {
    fn parse(value: &serde_json::Value) -> Result<Self, PluginCreateError> {
        let parsed = match value {
            serde_json::Value::Number(n) => match n.as_u64() {
                Some(1) => Some(Self::Grayscale),
                Some(2) => Some(Self::Rgb),
                Some(3) => Some(Self::YCbCr),
                Some(4) => Some(Self::Cmyk),
                _ => None,
            },
            serde_json::Value::String(s) => match s.to_ascii_uppercase().as_str() {
                "GRAYSCALE" | "MINISBLACK" | "GRAY" => Some(Self::Grayscale),
                "RGB" => Some(Self::Rgb),
                "YCBCR" => Some(Self::YCbCr),
                "CMYK" => Some(Self::Cmyk),
                _ => None,
            },
            _ => None,
        };
        parsed.ok_or_else(|| {
            PluginCreateError::Other(format!(
                "imagecodecs_jpeg: unsupported colour space {value}"
            ))
        })
    }
}

zarrs_plugin::impl_extension_aliases!(JpegCodec, v3: "imagecodecs_jpeg");

inventory::submit! {
    CodecPluginV3::new::<JpegCodec>()
}

fn base64_field(name: &str, value: &Option<String>) -> Result<Option<Vec<u8>>, PluginCreateError> {
    value
        .as_deref()
        .map(|s| {
            base64::engine::general_purpose::STANDARD
                .decode(s)
                .map_err(|e| PluginCreateError::Other(format!("imagecodecs_jpeg: {name}: {e}")))
        })
        .transpose()
}

impl JpegCodec {
    /// Create the codec from its configuration.
    ///
    /// # Errors
    /// Returns an error if `tables` or `header` is not base64, a colour space
    /// is unknown, or the configuration asks for a colour conversion other
    /// than YCbCr to RGB.
    pub fn new(configuration: JpegConfiguration) -> Result<Self, PluginCreateError> {
        let tables = base64_field("tables", &configuration.tables)?;
        if tables.as_ref().is_some_and(|t| t.len() < 4) {
            return Err(PluginCreateError::Other(
                "imagecodecs_jpeg: tables must hold at least SOI and EOI".to_string(),
            ));
        }
        let header = base64_field("header", &configuration.header)?;
        let colorspace = configuration
            .colorspace_jpeg
            .as_ref()
            .map(ColorSpace::parse)
            .transpose()?;
        if let Some(data) = configuration.colorspace_data.as_ref() {
            let data = ColorSpace::parse(data)?;
            let output = match colorspace {
                Some(ColorSpace::YCbCr) | None => ColorSpace::Rgb,
                Some(other) => other,
            };
            if data != output && !(data == ColorSpace::Grayscale && colorspace.is_none()) {
                return Err(PluginCreateError::Other(format!(
                    "imagecodecs_jpeg: decoding {colorspace:?} to {data:?} is unsupported"
                )));
            }
        }
        Ok(Self {
            configuration,
            tables,
            header,
            colorspace,
        })
    }

    fn photometric(&self, components: u64) -> PhotometricInterpretation {
        match self.colorspace {
            Some(ColorSpace::Rgb) => PhotometricInterpretation::RGB,
            Some(ColorSpace::YCbCr) => PhotometricInterpretation::YCbCr,
            Some(ColorSpace::Cmyk) => PhotometricInterpretation::CMYK,
            Some(ColorSpace::Grayscale) => PhotometricInterpretation::BlackIsZero,
            // libjpeg's guess for an unmarked stream: three components are
            // YCbCr, one is grayscale.
            None if components == 3 => PhotometricInterpretation::YCbCr,
            None if components == 4 => PhotometricInterpretation::CMYK,
            None => PhotometricInterpretation::BlackIsZero,
        }
    }
}

impl CodecTraitsV3 for JpegCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let configuration: JpegConfiguration = match metadata.configuration() {
            Some(_) => metadata.to_typed_configuration()?,
            None => JpegConfiguration::default(),
        };
        Ok(Codec::ArrayToBytes(Arc::new(Self::new(configuration)?)))
    }
}

impl CodecTraits for JpegCodec {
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

impl ArrayCodecTraits for JpegCodec {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(one_thread())
    }
}

impl ArrayToBytesCodecTraits for JpegCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        _shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
    ) -> Result<BytesRepresentation, CodecError> {
        check_uint8(data_type)?;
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
        Err(decode_only("imagecodecs_jpeg"))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytesRaw<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        check_uint8(data_type)?;
        let components = match shape.len() {
            2 => 1,
            3 => shape[2].get(),
            n => {
                return Err(CodecError::Other(format!(
                "imagecodecs_jpeg decodes [y, x] or [y, x, components] chunks, not {n} dimensions"
            )))
            }
        };
        let bytes = match &self.header {
            Some(header) => [header.as_slice(), &bytes, &[0xFF, 0xD9]].concat(),
            None => bytes.into_owned(),
        };
        if self.tables.is_some() && bytes.len() < 2 {
            return Err(CodecError::Other(
                "imagecodecs_jpeg: a chunk with tables must start with SOI".to_string(),
            ));
        }
        let decoded = decode_tile(
            "imagecodecs_jpeg",
            &JPEGDecoder,
            bytes,
            TileParameters {
                photometric: self.photometric(components),
                jpeg_tables: self.tables.as_deref(),
                lerc_parameters: None,
            },
            chunk_bytes(shape, 1),
        )?;
        Ok(ArrayBytes::from(decoded))
    }
}

fn check_uint8(data_type: &DataType) -> Result<(), CodecError> {
    if *data_type == zarrs::array::data_type::uint8() {
        Ok(())
    } else {
        Err(CodecError::Other(format!(
            "imagecodecs_jpeg decodes uint8 only, not {data_type:?}"
        )))
    }
}
