//! Decode every tile of every fixture through a zarrs codec chain and compare
//! with GDAL's own decode, byte for byte (JPEG within a tolerance). Then, for
//! the deflate fixtures, encode the pixels back and compare with the file's
//! decompressed tile bytes.
//!
//! The TIFFs are written by GDAL, except LERC: tifffile writes those with
//! Esri's library, and the reference is imagecodecs' decode, since the GDAL
//! build used lacks LERC.
//!
//! Regenerate the fixtures with `scripts/make_fixtures.py`.

use std::io::Read;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use zarrs::array::codec::api::{ArrayToBytesCodecTraits, CodecOptions};
use zarrs::array::codec::CodecChain;
use zarrs::array::{data_type, DataType, FillValue};
use zarrs::metadata::v3::MetadataV3;

// Link the crate so its codecs register with zarrs.
use zarr_raster_codecs as _;

#[derive(Deserialize)]
struct Fixture {
    name: String,
    data_type: String,
    width: usize,
    bands: usize,
    codecs: Vec<MetadataV3>,
    tiles: Vec<Tile>,
    /// Largest difference allowed per uint8 element (lossy JPEG); 0 = exact.
    tolerance: u8,
}

#[derive(Deserialize)]
struct Tile {
    offset: usize,
    length: usize,
    band: usize,
    y: usize,
    x: usize,
    shape: Vec<u64>,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The manifest's fixtures whose codecs this build has.
fn fixtures() -> Vec<Fixture> {
    let manifest = std::fs::read(fixtures_dir().join("manifest.json")).unwrap();
    let all: Vec<Fixture> = serde_json::from_slice(&manifest).unwrap();
    all.into_iter()
        .filter(|f| enabled(&serde_json::to_string(&f.codecs).unwrap()))
        .collect()
}

/// Whether this build has every codec `json` names: JPEG needs the
/// `async-tiff` feature, LERC the `lerc` feature.
fn enabled(json: &str) -> bool {
    (cfg!(feature = "async-tiff") || !json.contains("imagecodecs_jpeg"))
        && (cfg!(feature = "lerc") || !json.contains("imagecodecs_lerc"))
}

fn zarr_data_type(name: &str) -> DataType {
    match name {
        "uint8" => data_type::uint8(),
        "uint16" => data_type::uint16(),
        "int32" => data_type::int32(),
        "int64" => data_type::int64(),
        "float16" => data_type::float16(),
        "float32" => data_type::float32(),
        "float64" => data_type::float64(),
        other => panic!("unknown data type {other}"),
    }
}

fn shape(dims: &[u64]) -> Vec<NonZeroU64> {
    dims.iter().map(|&d| NonZeroU64::new(d).unwrap()).collect()
}

/// The decoded tile's element `(r, c, s)` and GDAL's pixel it should equal,
/// for every element inside the image (edge tiles hold padding beyond it).
/// Returns the largest uint8 difference seen.
fn compare_tile(
    fixture: &Fixture,
    tile: &Tile,
    expected: &[u8],
    decoded: &[u8],
    size: usize,
) -> u8 {
    let mut worst = 0;
    let height = expected.len() / (fixture.width * fixture.bands * size);
    let (rows, cols) = (tile.shape[0] as usize, tile.shape[1] as usize);
    let samples = tile.shape.get(2).copied().unwrap_or(1) as usize;
    for r in 0..rows.min(height - tile.y) {
        for c in 0..cols.min(fixture.width - tile.x) {
            for s in 0..samples {
                let band = if samples == 1 { tile.band } else { s };
                let got = ((r * cols + c) * samples + s) * size;
                let want =
                    (((tile.y + r) * fixture.width + tile.x + c) * fixture.bands + band) * size;
                let context = || {
                    format!(
                        "{}: tile at y={} x={} band={}, element ({r}, {c}, {s})",
                        fixture.name, tile.y, tile.x, tile.band
                    )
                };
                let (got, want) = (&decoded[got..got + size], &expected[want..want + size]);
                if fixture.tolerance == 0 {
                    assert_eq!(got, want, "{}", context());
                } else {
                    let diff = got[0].abs_diff(want[0]);
                    assert!(
                        diff <= fixture.tolerance,
                        "{}: differs by {diff}",
                        context()
                    );
                    worst = worst.max(diff);
                }
            }
        }
    }
    worst
}

#[test]
fn decode_matches_gdal() {
    let fixtures = fixtures();
    let all_codecs = cfg!(feature = "async-tiff") && cfg!(feature = "lerc");
    assert!(
        fixtures.len() >= if all_codecs { 91 } else { 60 },
        "manifest lists {} fixtures",
        fixtures.len()
    );
    let options = CodecOptions::default();
    let mut tiles = 0;
    for fixture in &fixtures {
        let tiff = std::fs::read(fixtures_dir().join(format!("{}.tif", fixture.name))).unwrap();
        let expected =
            std::fs::read(fixtures_dir().join(format!("{}.expected", fixture.name))).unwrap();
        let data_type = zarr_data_type(&fixture.data_type);
        let size = data_type.fixed_size().unwrap();
        let fill_value = FillValue::new(vec![0; size]);
        let chain = CodecChain::from_metadata(&fixture.codecs)
            .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        for tile in &fixture.tiles {
            let bytes = &tiff[tile.offset..tile.offset + tile.length];
            let decoded = chain
                .decode(
                    bytes.into(),
                    &shape(&tile.shape),
                    &data_type,
                    &fill_value,
                    &options,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", fixture.name))
                .into_fixed()
                .unwrap();
            let worst = compare_tile(fixture, tile, &expected, &decoded, size);
            if worst > 0 {
                eprintln!("{}: largest difference {worst}", fixture.name);
            }
            tiles += 1;
        }
    }
    eprintln!("{tiles} tiles in {} fixtures match GDAL", fixtures.len());
}

/// Encoding the decoded tile without the final zlib step reproduces the
/// file's decompressed tile bytes exactly, padding included.
#[test]
fn encode_matches_gdal() {
    let options = CodecOptions::default();
    for fixture in fixtures() {
        let tiff = std::fs::read(fixtures_dir().join(format!("{}.tif", fixture.name))).unwrap();
        let data_type = zarr_data_type(&fixture.data_type);
        let size = data_type.fixed_size().unwrap();
        let fill_value = FillValue::new(vec![0; size]);
        let (zlib, uncompressed) = fixture.codecs.split_last().unwrap();
        if zlib.name() != "numcodecs.zlib" {
            continue;
        }
        let full = CodecChain::from_metadata(&fixture.codecs).unwrap();
        let chain = CodecChain::from_metadata(uncompressed).unwrap();
        for tile in &fixture.tiles {
            let bytes = &tiff[tile.offset..tile.offset + tile.length];
            let mut raw = Vec::new();
            flate2::read::ZlibDecoder::new(bytes)
                .read_to_end(&mut raw)
                .unwrap();
            let shape = shape(&tile.shape);
            let decoded = full
                .decode(bytes.into(), &shape, &data_type, &fill_value, &options)
                .unwrap();
            let encoded = chain
                .encode(decoded, &shape, &data_type, &fill_value, &options)
                .unwrap();
            assert!(
                encoded[..] == raw[..],
                "{}: tile at y={} x={} band={} re-encodes differently",
                fixture.name,
                tile.y,
                tile.x,
                tile.band
            );
        }
    }
}
