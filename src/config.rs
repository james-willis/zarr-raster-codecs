//! The configuration shared by `imagecodecs_delta` and `imagecodecs_floatpred`.

use serde::{Deserialize, Serialize};
use zarrs::array::codec::api::CodecError;
use zarrs::metadata::Configuration;
use zarrs::plugin::PluginCreateError;

use crate::predictor::RowLayout;

/// `{"axis": <int>, "dist": <int>}`, as imagecodecs writes it.
///
/// `axis` is the differencing axis, negative values counting from the end.
/// `dist` must be 1, the only distance TIFF uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictorConfiguration {
    /// The differencing axis. Defaults to -1, the last axis.
    #[serde(default = "default_axis")]
    pub axis: i64,
    /// The differencing distance. Defaults to 1.
    #[serde(default = "default_dist")]
    pub dist: i64,
}

fn default_axis() -> i64 {
    -1
}

fn default_dist() -> i64 {
    1
}

impl Default for PredictorConfiguration {
    fn default() -> Self {
        Self {
            axis: default_axis(),
            dist: default_dist(),
        }
    }
}

impl PredictorConfiguration {
    pub(crate) fn validate(self) -> Result<Self, PluginCreateError> {
        if self.dist != 1 {
            return Err(PluginCreateError::Other(format!(
                "dist {} is unsupported, only 1",
                self.dist
            )));
        }
        Ok(self)
    }

    pub(crate) fn to_configuration(self) -> Configuration {
        match serde_json::to_value(self) {
            Ok(serde_json::Value::Object(map)) => Configuration::from(map),
            _ => unreachable!("a struct serialises to a JSON object"),
        }
    }

    /// The row layout of a chunk of `shape`.
    pub(crate) fn layout(&self, shape: &[u64]) -> Result<RowLayout, CodecError> {
        let ndim = shape.len() as i64;
        let axis = if self.axis < 0 {
            self.axis + ndim
        } else {
            self.axis
        };
        if !(0..ndim).contains(&axis) {
            return Err(CodecError::Other(format!(
                "axis {} is out of range for a chunk of {ndim} dimensions",
                self.axis
            )));
        }
        RowLayout::new(shape, axis as usize)
            .ok_or_else(|| CodecError::Other(format!("chunk shape {shape:?} is too large")))
    }
}

/// The element size of a fixed-size data type, if the predictors support it.
pub(crate) fn element_size(
    data_type: &zarrs::array::DataType,
    allowed: &[usize],
    codec: &str,
) -> Result<usize, CodecError> {
    match data_type.fixed_size() {
        Some(size) if allowed.contains(&size) => Ok(size),
        _ => Err(CodecError::Other(format!(
            "{codec} does not support data type {data_type:?}: elements must be {allowed:?} bytes"
        ))),
    }
}
