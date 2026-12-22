//! `imagecodecs_delta`: TIFF Predictor 2 (horizontal differencing), array to array.

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::api::{
    ArrayBytes, ArrayCodecTraits, ArrayToArrayCodecTraits, Codec, CodecError, CodecMetadataOptions,
    CodecOptions, CodecPluginV3, CodecTraits, CodecTraitsV3, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency,
};
use zarrs::array::{DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::Configuration;
use zarrs::plugin::{PluginCreateError, ZarrVersion};

use crate::config::{element_size, PredictorConfiguration};
use crate::predictor::{delta_decode, delta_encode};

const SIZES: &[usize] = &[1, 2, 4, 8];

/// Horizontal differencing along one axis, restarting at every row.
///
/// Decoding is a running sum along `axis` in the unsigned integer of the
/// element width, wrapping. Floating-point elements are summed as their bit
/// patterns, which is what GDAL writes for `PREDICTOR=2` on floats. For a
/// pixel-interleaved `[y, x, sample]` chunk use `axis: -2`; for `[y, x]` use
/// `axis: -1`.
#[derive(Clone, Debug, Default)]
pub struct DeltaCodec {
    configuration: PredictorConfiguration,
}

zarrs_plugin::impl_extension_aliases!(DeltaCodec, v3: "imagecodecs_delta");

inventory::submit! {
    CodecPluginV3::new::<DeltaCodec>()
}

impl DeltaCodec {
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

impl CodecTraitsV3 for DeltaCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let configuration: PredictorConfiguration = match metadata.configuration() {
            Some(_) => metadata.to_typed_configuration()?,
            None => PredictorConfiguration::default(),
        };
        Ok(Codec::ArrayToArray(Arc::new(Self::new(configuration)?)))
    }
}

impl CodecTraits for DeltaCodec {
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

impl ArrayCodecTraits for DeltaCodec {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToArrayCodecTraits for DeltaCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self as Arc<dyn ArrayToArrayCodecTraits>
    }

    fn encoded_data_type(&self, decoded_data_type: &DataType) -> Result<DataType, CodecError> {
        element_size(decoded_data_type, SIZES, "imagecodecs_delta")?;
        Ok(decoded_data_type.clone())
    }

    fn encoded_fill_value(
        &self,
        _decoded_data_type: &DataType,
        decoded_fill_value: &FillValue,
    ) -> Result<FillValue, CodecError> {
        // A chunk of one element is its own difference.
        Ok(decoded_fill_value.clone())
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let size = element_size(data_type, SIZES, "imagecodecs_delta")?;
        let layout = self.configuration.layout(&dims(shape))?;
        let mut bytes = bytes.into_fixed()?.into_owned();
        delta_encode(&mut bytes, size, layout);
        Ok(ArrayBytes::from(bytes))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let size = element_size(data_type, SIZES, "imagecodecs_delta")?;
        let layout = self.configuration.layout(&dims(shape))?;
        let mut bytes = bytes.into_fixed()?.into_owned();
        delta_decode(&mut bytes, size, layout);
        Ok(ArrayBytes::from(bytes))
    }
}

pub(crate) fn dims(shape: &[NonZeroU64]) -> Vec<u64> {
    shape.iter().map(|d| d.get()).collect()
}
