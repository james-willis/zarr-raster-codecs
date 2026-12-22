//! Metadata round trips and corrupt input, for every codec.

use std::num::NonZeroU64;

use zarrs::array::codec::api::{ArrayToBytesCodecTraits, CodecOptions};
use zarrs::array::codec::CodecChain;
use zarrs::array::{data_type, DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;

use zarr_raster_codecs as _;

/// Whether this build has every codec `json` names: LERC needs the `lerc`
/// feature.
fn enabled(json: &str) -> bool {
    cfg!(feature = "lerc") || !json.contains("imagecodecs_lerc")
}

fn chain(json: &str) -> CodecChain {
    let metadata: Vec<MetadataV3> = serde_json::from_str(json).unwrap();
    CodecChain::from_metadata(&metadata).unwrap()
}

fn decode(json: &str, bytes: &[u8], shape: &[u64], data_type: DataType) -> Result<Vec<u8>, String> {
    let shape: Vec<NonZeroU64> = shape.iter().map(|&d| NonZeroU64::new(d).unwrap()).collect();
    let size = data_type.fixed_size().unwrap();
    chain(json)
        .decode(
            bytes.into(),
            &shape,
            &data_type,
            &FillValue::new(vec![0; size]),
            &CodecOptions::default(),
        )
        .map(|b| b.into_fixed().unwrap().into_owned())
        .map_err(|e| e.to_string())
}

#[test]
fn metadata_round_trips() {
    for json in [
        r#"[{"name":"imagecodecs_delta","configuration":{"axis":-2,"dist":1}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
        r#"[{"name":"imagecodecs_floatpred","configuration":{"axis":-1,"dist":1}}]"#,
        r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"imagecodecs_lzw"}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"colorspace_jpeg":"YCbCr","level":90,"tables":"/9j/2Q=="}}]"#,
        r#"[{"name":"imagecodecs_lerc","configuration":{"compression":"zstd","level":0.0}}]"#,
        r#"[{"name":"imagecodecs_jpeg"}]"#,
        r#"[{"name":"imagecodecs_lerc"}]"#,
    ]
    .into_iter()
    .filter(|json| enabled(json))
    {
        let written =
            serde_json::to_value(chain(json).create_metadatas(&Default::default())).unwrap();
        let mut read: serde_json::Value = serde_json::from_str(json).unwrap();
        // zarrs writes an empty configuration where the input had none.
        for codec in read.as_array_mut().unwrap() {
            codec
                .as_object_mut()
                .unwrap()
                .entry("configuration")
                .or_insert_with(|| serde_json::json!({}));
        }
        assert_eq!(written, read, "{json}");
    }
}

#[test]
fn defaults_match_imagecodecs() {
    // No configuration means axis -1, dist 1.
    let written = chain(
        r#"[{"name":"imagecodecs_delta"},{"name":"bytes","configuration":{"endian":"little"}}]"#,
    )
    .create_metadatas(&Default::default());
    let written = serde_json::to_value(&written[0]).unwrap();
    assert_eq!(
        written["configuration"],
        serde_json::json!({"axis": -1, "dist": 1})
    );
}

#[test]
fn bad_configurations_are_rejected() {
    for json in [
        r#"[{"name":"imagecodecs_delta","configuration":{"dist":2}},{"name":"bytes"}]"#,
        r#"[{"name":"imagecodecs_delta","configuration":{"axis":-1,"other":1}},{"name":"bytes"}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"tables":"not base64!"}}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"colorspace_jpeg":"LAB"}}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"colorspace_jpeg":"RGB","colorspace_data":"YCbCr"}}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"colorspace_data":"YCbCr"}}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"colorspace_jpeg":"CMYK"}}]"#,
        r#"[{"name":"imagecodecs_jpeg","configuration":{"quality":90}}]"#,
        r#"[{"name":"imagecodecs_lerc","configuration":{"quality":90}}]"#,
        r#"[{"name":"bytes"},{"name":"imagecodecs_lzw","configuration":{"level":1}}]"#,
    ]
    .into_iter()
    .filter(|json| enabled(json))
    {
        let metadata: Vec<MetadataV3> = serde_json::from_str(json).unwrap();
        assert!(
            CodecChain::from_metadata(&metadata).is_err(),
            "{json} was accepted"
        );
    }
}

#[test]
fn axis_out_of_range_is_an_error() {
    let json = r#"[{"name":"imagecodecs_delta","configuration":{"axis":-3}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
    assert!(decode(json, &[0; 4], &[2, 2], data_type::uint8()).is_err());
}

#[test]
fn unsupported_data_types_are_errors() {
    let floatpred = r#"[{"name":"imagecodecs_floatpred"}]"#;
    assert!(decode(floatpred, &[0; 4], &[4], data_type::uint8()).is_err());
    let jpeg = r#"[{"name":"imagecodecs_jpeg"}]"#;
    assert!(!enabled(jpeg) || decode(jpeg, &[0; 4], &[2, 2], data_type::uint16()).is_err());
}

#[test]
fn corrupt_chunks_are_errors_not_panics() {
    let garbage: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(97)).collect();
    let cases: &[(&str, &[u64], DataType)] = &[
        (
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"imagecodecs_lzw"}]"#,
            &[8, 8],
            data_type::uint8(),
        ),
        (
            r#"[{"name":"imagecodecs_jpeg"}]"#,
            &[8, 8],
            data_type::uint8(),
        ),
        (
            r#"[{"name":"imagecodecs_jpeg","configuration":{"tables":"/9j/2Q=="}}]"#,
            &[8, 8, 3],
            data_type::uint8(),
        ),
        (
            r#"[{"name":"imagecodecs_lerc"}]"#,
            &[8, 8],
            data_type::float32(),
        ),
        (
            r#"[{"name":"imagecodecs_floatpred"}]"#,
            &[8, 8],
            data_type::float32(),
        ),
    ];
    for (json, shape, data_type) in cases.iter().filter(|(json, _, _)| enabled(json)) {
        for bytes in [&garbage[..], &garbage[..1], &[][..]] {
            assert!(
                decode(json, bytes, shape, data_type.clone()).is_err(),
                "{json} accepted {} bytes",
                bytes.len()
            );
        }
    }
}
