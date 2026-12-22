//! `imagecodecs_floatpred`: TIFF Predictor 3 (floating point), array to bytes.

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::api::{
    ArrayBytes, ArrayBytesRaw, ArrayCodecTraits, ArrayToBytesCodecTraits, BytesRepresentation,
    Codec, CodecError, CodecMetadataOptions, CodecOptions, CodecPluginV3, CodecTraits,
    CodecTraitsV3, PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
};
use zarrs::array::{DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::Configuration;
use zarrs::plugin::{PluginCreateError, ZarrVersion};

use crate::config::{element_size, PredictorConfiguration};
use crate::delta::dims;
use crate::predictor::{floatpred_decode, floatpred_encode};

const SIZES: &[usize] = &[2, 4, 8];

/// The TIFF floating-point predictor, in place of the `bytes` codec.
///
/// Each row of `x * s` samples (`x` along `axis`, `s` the product of the
/// dimensions after it) is stored as byte planes, most significant byte
/// first, then differenced byte by byte with stride `s`. The encoded bytes
/// do not depend on byte order, so the codec takes no `endian`.
#[derive(Clone, Debug, Default)]
pub struct FloatPredCodec {
    configuration: PredictorConfiguration,
}

zarrs_plugin::impl_extension_aliases!(FloatPredCodec, v3: "imagecodecs_floatpred");

inventory::submit! {
    CodecPluginV3::new::<FloatPredCodec>()
}

impl FloatPredCodec {
    /// Create the codec from its configuration.
    ///
    /// # Errors
    /// Returns an error if `dist` is not 1.
    pub fn new(configuration: PredictorConfiguration) -> Result<Self, PluginCreateError> {
        Ok(Self {
            configuration: configuration.validate()?,
        })
    }
}

impl CodecTraitsV3 for FloatPredCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let configuration: PredictorConfiguration = match metadata.configuration() {
            Some(_) => metadata.to_typed_configuration()?,
            None => PredictorConfiguration::default(),
        };
        Ok(Codec::ArrayToBytes(Arc::new(Self::new(configuration)?)))
    }
}

impl CodecTraits for FloatPredCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        Some(self.configuration.to_configuration())
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl ArrayCodecTraits for FloatPredCodec {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for FloatPredCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
    ) -> Result<BytesRepresentation, CodecError> {
        let size = element_size(data_type, SIZES, "imagecodecs_floatpred")?;
        let bytes = shape
            .iter()
            .try_fold(size as u64, |n, d| n.checked_mul(d.get()))
            .ok_or_else(|| CodecError::Other(format!("chunk shape {shape:?} is too large")))?;
        Ok(BytesRepresentation::FixedSize(bytes))
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let size = element_size(data_type, SIZES, "imagecodecs_floatpred")?;
        let layout = self.configuration.layout(&dims(shape))?;
        let bytes = bytes.into_fixed()?;
        Ok(floatpred_encode(&bytes, size, layout).into())
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytesRaw<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let size = element_size(data_type, SIZES, "imagecodecs_floatpred")?;
        let layout = self.configuration.layout(&dims(shape))?;
        let expected = layout.samples() * size;
        if bytes.len() != expected {
            return Err(CodecError::Other(format!(
                "imagecodecs_floatpred expected {expected} bytes for the chunk, got {}",
                bytes.len()
            )));
        }
        let mut encoded = bytes.into_owned();
        Ok(ArrayBytes::from(floatpred_decode(
            &mut encoded,
            size,
            layout,
        )))
    }
}
