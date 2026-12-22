//! `imagecodecs_jpeg`: baseline JPEG tiles, including TIFF's shared
//! JPEGTables, array to bytes, decode only. Decoding is `jpeg-decoder`.
//!
//! Colour spaces follow imagecodecs: `colorspace_jpeg` is the colour space
//! of the compressed data and `colorspace_data` the one wanted out, which
//! defaults to `colorspace_jpeg` (no conversion). With neither set, the
//! stream's own markers decide, as libjpeg does.

use std::num::NonZeroU64;
use std::sync::Arc;

use base64::Engine;
use jpeg_decoder::{ColorTransform, PixelFormat};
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

/// The configuration imagecodecs writes for `imagecodecs_jpeg`.
///
/// Decoding reads `tables`, `header`, `colorspace_jpeg` and
/// `colorspace_data`; the encoder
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
    /// Colour space wanted after decoding; defaults to `colorspace_jpeg`.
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

/// A JPEG tile decoded to `[y, x]` or `[y, x, components]` uint8, with any
/// number of length-1 axes added.
#[derive(Clone, Debug)]
pub struct JpegCodec {
    configuration: JpegConfiguration,
    tables: Option<Vec<u8>>,
    header: Option<Vec<u8>>,
    output: Output,
}

/// What a decode does with the stream's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Output {
    /// Whatever the stream's markers say, as libjpeg does: one component is
    /// grey, three are YCbCr (converted to RGB) unless an Adobe or component
    /// ID marker says RGB. `components` is set when `colorspace_data` asks
    /// for grey (1) or RGB (3).
    Markers { components: Option<usize> },
    /// The components as stored, `components` of them.
    Raw { components: usize },
    /// Three YCbCr components converted to RGB.
    YCbCrToRgb,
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
        let parse = |v: &Option<serde_json::Value>| v.as_ref().map(ColorSpace::parse).transpose();
        let jpeg = parse(&configuration.colorspace_jpeg)?;
        let data = parse(&configuration.colorspace_data)?;
        let unsupported = || {
            PluginCreateError::Other(format!(
                "imagecodecs_jpeg: decoding {jpeg:?} to {data:?} is unsupported"
            ))
        };
        use ColorSpace::{Cmyk, Grayscale, Rgb, YCbCr};
        let output = match (jpeg, data.or(jpeg)) {
            // Four-component (CMYK, YCCK) streams: libjpeg and jpeg-decoder
            // disagree on Adobe's inverted CMYK, so they are not decoded.
            (Some(Cmyk), _) | (_, Some(Cmyk)) => return Err(unsupported()),
            (None, None) => Output::Markers { components: None },
            (None, Some(Rgb)) => Output::Markers {
                components: Some(3),
            },
            (None, Some(Grayscale)) => Output::Markers {
                components: Some(1),
            },
            (None, Some(YCbCr)) => return Err(unsupported()),
            (Some(YCbCr), Some(Rgb)) => Output::YCbCrToRgb,
            (Some(j), Some(d)) if j == d => Output::Raw {
                components: if j == Grayscale { 1 } else { 3 },
            },
            _ => return Err(unsupported()),
        };
        Ok(Self {
            configuration,
            tables,
            header,
            output,
        })
    }

    /// The stream the decoder reads: `header` before the chunk (and an EOI
    /// after), then `tables` spliced in place of the chunk's SOI.
    fn stream(&self, chunk: &[u8]) -> Result<Vec<u8>, CodecError> {
        let chunk: std::borrow::Cow<[u8]> = match &self.header {
            Some(header) => [header.as_slice(), chunk, &[0xFF, 0xD9]].concat().into(),
            None => chunk.into(),
        };
        Ok(match &self.tables {
            Some(tables) => {
                if !chunk.starts_with(&[0xFF, 0xD8]) {
                    return Err(CodecError::Other(
                        "imagecodecs_jpeg: a chunk with tables must start with SOI".to_string(),
                    ));
                }
                [&tables[..tables.len() - 2], &chunk[2..]].concat()
            }
            None => chunk.into_owned(),
        })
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
        let expected = chunk_bytes("imagecodecs_jpeg", shape, 1)?;
        let stream = self.stream(&bytes)?;
        let decoded = guarded("imagecodecs_jpeg", || {
            let error =
                |e: jpeg_decoder::Error| CodecError::Other(format!("imagecodecs_jpeg: {e}"));
            let mut decoder = jpeg_decoder::Decoder::new(stream.as_slice());
            decoder.read_info().map_err(error)?;
            let info = decoder.info().ok_or_else(|| {
                CodecError::Other("imagecodecs_jpeg: no frame header".to_string())
            })?;
            let components = match info.pixel_format {
                PixelFormat::L8 => 1,
                PixelFormat::RGB24 => 3,
                PixelFormat::CMYK32 | PixelFormat::L16 => {
                    return Err(CodecError::Other(format!(
                        "imagecodecs_jpeg: {:?} streams are not supported",
                        info.pixel_format
                    )))
                }
            };
            // Check the frame against the chunk before decoding anything.
            let want = match self.output {
                Output::Markers { components } => components,
                Output::Raw { components } => Some(components),
                Output::YCbCrToRgb => Some(3),
            };
            if want.is_some_and(|w| w != components) {
                return Err(CodecError::Other(format!(
                    "imagecodecs_jpeg: the configured colour space needs {} components, the stream has {components}",
                    want.unwrap_or(0)
                )));
            }
            let frame = [
                u64::from(info.height),
                u64::from(info.width),
                components as u64,
            ];
            // The chunk is the frame's [y, x, components], with any number
            // of length-1 axes added (a band or time axis chunked by 1, or
            // no component axis for grey). Those axes don't change the
            // pixel order, so drop them on both sides and compare.
            let squeeze =
                |dims: &[u64]| dims.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
            let dims: Vec<u64> = shape.iter().map(|d| d.get()).collect();
            if squeeze(&dims) != squeeze(&frame) {
                return Err(CodecError::Other(format!(
                    "imagecodecs_jpeg: a {}x{}x{components} stream does not fit chunk shape {dims:?}",
                    info.height, info.width
                )));
            }
            match self.output {
                Output::Markers { .. } => {}
                // jpeg-decoder's `None` writes three components band by
                // band; `RGB` interleaves them without converting.
                Output::Raw { components: 3 } => decoder.set_color_transform(ColorTransform::RGB),
                Output::Raw { .. } => decoder.set_color_transform(ColorTransform::None),
                Output::YCbCrToRgb => decoder.set_color_transform(ColorTransform::YCbCr),
            }
            decoder.set_max_decoding_buffer_size(expected);
            decoder.decode().map_err(error)
        })?;
        if decoded.len() != expected {
            return Err(CodecError::Other(format!(
                "imagecodecs_jpeg decoded {} bytes, but the chunk holds {expected}",
                decoded.len()
            )));
        }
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
