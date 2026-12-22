//! Single chunks made with imagecodecs (`tests/fixtures/cases.json`): each
//! decodes to imagecodecs' own decode, or is an error where it should be.

use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use zarrs::array::codec::api::{ArrayToBytesCodecTraits, CodecOptions};
use zarrs::array::codec::CodecChain;
use zarrs::array::{data_type, DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;

use zarr_raster_codecs as _;

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    codecs: Vec<MetadataV3>,
    data_type: String,
    shape: Vec<u64>,
    error: bool,
    tolerance: u8,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn zarr_data_type(name: &str) -> DataType {
    match name {
        "uint8" => data_type::uint8(),
        "int16" => data_type::int16(),
        "int32" => data_type::int32(),
        "float32" => data_type::float32(),
        other => panic!("no data type {other}"),
    }
}

#[test]
fn chunks_decode_as_imagecodecs_does() {
    let cases: Vec<Case> =
        serde_json::from_slice(&std::fs::read(fixtures_dir().join("cases.json")).unwrap()).unwrap();
    assert!(cases.len() >= 20, "cases.json lists {} cases", cases.len());
    for case in cases {
        let json = serde_json::to_string(&case.codecs).unwrap();
        if !cfg!(feature = "lerc") && json.contains("imagecodecs_lerc") {
            continue;
        }
        let chunk = std::fs::read(fixtures_dir().join(format!("case_{}.bin", case.name))).unwrap();
        let data_type = zarr_data_type(&case.data_type);
        let size = data_type.fixed_size().unwrap();
        let shape: Vec<NonZeroU64> = case
            .shape
            .iter()
            .map(|&d| NonZeroU64::new(d).unwrap())
            .collect();
        let result = CodecChain::from_metadata(&case.codecs)
            .map_err(|e| e.to_string())
            .and_then(|chain| {
                chain
                    .decode(
                        chunk.as_slice().into(),
                        &shape,
                        &data_type,
                        &FillValue::new(vec![0; size]),
                        &CodecOptions::default(),
                    )
                    .map(|b| b.into_fixed().unwrap().into_owned())
                    .map_err(|e| e.to_string())
            });
        if case.error {
            assert!(
                result.is_err(),
                "{}: decoded, but should be an error",
                case.name
            );
            continue;
        }
        let decoded = result.unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let expected =
            std::fs::read(fixtures_dir().join(format!("case_{}.expected", case.name))).unwrap();
        assert_eq!(decoded.len(), expected.len(), "{}: length", case.name);
        let worst = decoded
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= case.tolerance,
            "{}: differs from imagecodecs by {worst}",
            case.name
        );
    }
}
