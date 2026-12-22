//! Zarr v3 codecs for [`zarrs`] that decode raster tiles: the TIFF predictors,
//! LZW, JPEG with TIFF's shared tables, and LERC.
//!
//! Codec names and configurations match imagecodecs' Zarr v3 codecs
//! (`imagecodecs/zarr.py`), so a codec list written for one reads in the
//! other. Codecs register with zarrs when this crate is linked: build a
//! `CodecChain` from metadata as usual.
//!
//! | Name | Type | TIFF |
//! | --- | --- | --- |
//! | `imagecodecs_delta` | array to array | Predictor 2 |
//! | `imagecodecs_floatpred` | array to bytes | Predictor 3 |
//! | `imagecodecs_lzw` | bytes to bytes, decode only | Compression 5 |
//! | `imagecodecs_jpeg` | array to bytes, decode only | Compression 7 |
//! | `imagecodecs_lerc` | array to bytes, decode only (`lerc` feature) | Compression 34887 |
//!
//! The predictor kernels are adapted from async-tiff. LZW decodes with
//! `weezl`, JPEG with `jpeg-decoder` and LERC with Esri's library (`lerc`).

// `inventory::submit!` expands to a `target_os = "qnx"` check this rustc
// does not list.
#![allow(unexpected_cfgs)]

mod config;
mod delta;
mod floatpred;
mod jpeg;
#[cfg(feature = "lerc")]
mod lerc;
mod lzw;
pub mod predictor;
mod tiff_decode;

pub use config::PredictorConfiguration;
pub use delta::DeltaCodec;
pub use floatpred::FloatPredCodec;
pub use jpeg::{JpegCodec, JpegConfiguration};
#[cfg(feature = "lerc")]
pub use lerc::{LercCodec, LercConfiguration};
pub use lzw::LzwCodec;
