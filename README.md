# zarr-raster-codecs

Zarr v3 codecs for [zarrs](https://github.com/zarrs/zarrs) that decode raster
tiles in place: a TIFF or COG tile becomes a Zarr chunk, read by byte range and
decoded by a codec chain.

The codec names and configurations are imagecodecs' Zarr v3 codecs
(`imagecodecs/zarr.py`, the `imagecodecs-zarr` package). A codec list written
for zarr-python with imagecodecs decodes here, and the reverse.

| Codec | Type | TIFF tag value | Implementation |
| --- | --- | --- | --- |
| `imagecodecs_delta` | array to array | Predictor 2 | adapted from async-tiff |
| `imagecodecs_floatpred` | array to bytes | Predictor 3 | adapted from async-tiff |
| `imagecodecs_lzw` | bytes to bytes, decode only | Compression 5 | `weezl`, with TIFF's early code-size switch |
| `imagecodecs_jpeg` | array to bytes, decode only | Compression 7, with JPEGTables | `jpeg-decoder` |
| `imagecodecs_lerc` | array to bytes, decode only | Compression 34887, raw, deflate or zstd | Esri LERC via `lerc` (`lerc` feature, on by default) |

Deflate (`numcodecs.zlib`), zstd and uncompressed (`bytes`) tiles need no codec
from here: zarrs has them.

## Features

| Feature | Default | Enables |
| --- | --- | --- |
| `lerc` | yes | `imagecodecs_lerc`; builds Esri's C++ LERC library |

The crate takes `zstd` 0.13 or 0.14, whichever the rest of the build uses, so
it links into a build held on 0.13 (DataFusion 55 and arrow 59, for example).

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
- JPEG chunks are uint8 `[y, x]` or `[y, x, 3]`, optionally with length-1
  axes added (`[1, y, x, 3]` in a `[time, y, x, c]` array chunked by 1), and
  the JPEG frame must be the chunk's size. Set `tables` to the TIFF JPEGTables bytes (base64) and
  `colorspace_jpeg` from Photometric: `"YCbCr"`, `"RGB"` or `"GRAYSCALE"`.
  For YCbCr, also set `colorspace_data: "RGB"` to get RGB pixels: as in
  imagecodecs, `colorspace_data` defaults to `colorspace_jpeg`, so without it
  the YCbCr components come back as stored. With neither set, the stream's
  JFIF, Adobe and component-ID markers decide, as in libjpeg. Four-component
  (CMYK, YCCK) and 12-bit JPEG are not supported.

## Tests

`tests/fixtures` holds small TIFFs written by GDAL 3.13 (LERC by tifffile,
since that GDAL build lacks it) and the reference decode of each.
`tests/gdal_fixtures.rs` decodes every tile through a zarrs codec chain and
compares it with the reference: exactly, except JPEG, where jpeg-decoder and
libjpeg-turbo differ by up to 2 levels. It also re-encodes the predictor tiles
and checks them against the file's bytes. The fixture script checks that
imagecodecs decodes the JPEG tiles with the same codec configuration.

`tests/imagecodecs_cases.rs` decodes single chunks made with imagecodecs
(JPEG colour-space combinations, LERC blobs) and compares them with
imagecodecs' decode, and checks that mismatched shapes, types and colour
spaces are errors.

Regenerate the fixtures (needs GDAL on `PATH`):

```sh
uv run --with numpy --with tifffile --with imagecodecs==2026.11.11 python -I scripts/make_fixtures.py
```

## Licence

MIT OR Apache-2.0.
