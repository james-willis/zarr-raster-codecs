# zarr-raster-codecs

Zarr v3 codecs for [zarrs](https://github.com/zarrs/zarrs) that decode raster
tiles in place: a TIFF or COG tile becomes a Zarr chunk, read by byte range and
decoded by a codec chain.

The codec names and configurations are imagecodecs' Zarr v3 codecs
(`imagecodecs/zarr.py`, the `imagecodecs-zarr` package). A codec list written
for zarr-python with imagecodecs decodes here, and the reverse.

| Codec | Type | TIFF tag value | Implementation |
| --- | --- | --- | --- |
| `imagecodecs_delta` | array to array | Predictor 2 | copied from async-tiff |
| `imagecodecs_floatpred` | array to bytes | Predictor 3 | copied from async-tiff |
| `imagecodecs_lzw` | bytes to bytes, decode only | Compression 5 | `weezl`, as async-tiff calls it |
| `imagecodecs_jpeg` | array to bytes, decode only | Compression 7, with JPEGTables | async-tiff `JPEGDecoder` |
| `imagecodecs_lerc` | array to bytes, decode only | Compression 34887, raw, deflate or zstd | async-tiff `LercDecoder` (Esri LERC, `lerc` feature, on by default) |

Deflate (`numcodecs.zlib`), zstd and uncompressed (`bytes`) tiles need no codec
from here: zarrs has them.

## Features

| Feature | Default | Enables |
| --- | --- | --- |
| `async-tiff` | yes | `imagecodecs_jpeg` (and the decoders `lerc` builds on) |
| `lerc` | yes | `imagecodecs_lerc`; builds Esri's C++ LERC library |

The predictors and LZW need neither. async-tiff 0.4 depends on `zstd` 0.14,
so with both features off the crate also links into a build pinned to
`zstd` 0.13 (DataFusion 55 and arrow 59, for example).

## Use

Link the crate; its codecs register with zarrs at link time.

```rust
use zarr_raster_codecs as _;

let codecs: Vec<MetadataV3> = serde_json::from_str(r#"[
  {"name": "imagecodecs_delta", "configuration": {"axis": -2, "dist": 1}},
  {"name": "bytes", "configuration": {"endian": "little"}},
  {"name": "numcodecs.zlib", "configuration": {"level": 6}}
]"#)?;
let chain = CodecChain::from_metadata(&codecs)?;
```

## Chunk layout

- Pixel-interleaved tiles (PlanarConfiguration 1) are `[y, x, sample]` chunks,
  and both predictors take `axis: -2`.
- Band-separate tiles (PlanarConfiguration 2) are `[y, x]` chunks per band,
  with `axis: -1`.
- Tiles are always full size, padding included. The last strip of a striped
  TIFF holds only the rows left, so its chunk is shorter.
- JPEG chunks are uint8 `[y, x]` or `[y, x, 3]`. Set `tables` to the TIFF
  JPEGTables bytes (base64) and `colorspace_jpeg` from Photometric:
  `"YCbCr"` (decoded to RGB), `"RGB"` or `"GRAYSCALE"`.

## Tests

`tests/fixtures` holds small TIFFs written by GDAL 3.13 (LERC by tifffile,
since that GDAL build lacks it) and the reference decode of each.
`tests/gdal_fixtures.rs` decodes every tile through a zarrs codec chain and
compares it with the reference: exactly, except JPEG, where async-tiff's
decoder and libjpeg-turbo differ by up to 2 levels. It also re-encodes the
predictor tiles and checks them against the file's bytes.

Regenerate the fixtures (needs GDAL on `PATH`):

```sh
uv run --with numpy --with tifffile --with imagecodecs python -I scripts/make_fixtures.py
```

## Licence

MIT OR Apache-2.0.
