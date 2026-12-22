"""Regenerate tests/fixtures: TIFFs written by GDAL, and GDAL's own decode of them.

Run from the repository root (needs GDAL's command-line tools on PATH):

    uv run --with numpy --with tifffile --with imagecodecs==2026.11.11 python -I scripts/make_fixtures.py

For each TIFF it writes `<name>.tif`, `<name>.expected` (GDAL's decoded
pixels, pixel-interleaved, native little-endian) and an entry in
`manifest.json` with each tile's byte range, chunk shape and the Zarr codec
list that should decode it. JPEG tiles are also decoded with imagecodecs
using that codec list, and must agree with GDAL.

`cases.json` lists single chunks (`case_<name>.bin`) made with imagecodecs:
codec lists and streams where this crate must match imagecodecs' decode
(`case_<name>.expected`), or must return an error.
"""

import base64
import json
import pathlib
import subprocess
import sys
import zlib

import imagecodecs
import numpy as np
import tifffile

OUT = pathlib.Path("tests/fixtures")
HEIGHT, WIDTH, TILE, ROWS_PER_STRIP = 20, 37, 16, 6
# libjpeg-turbo (GDAL, imagecodecs) and jpeg-decoder differ slightly in IDCT
# and chroma upsampling.
JPEG_TOLERANCE = 2

ZARR_TYPES = {
    "uint8": "uint8", "uint16": "uint16", "int32": "int32", "int64": "int64",
    "float16": "float16", "float32": "float32", "float64": "float64",
}
ENVI_TYPES = {"uint8": 1, "int32": 3, "float32": 4, "float64": 5, "uint16": 12, "int64": 14}


def source(dtype: str, bands: int, smooth: bool = False) -> pathlib.Path:
    """Pixels as a band-sequential ENVI file GDAL can read: random, or a
    smooth gradient for lossy JPEG."""
    rng = np.random.default_rng(zlib.crc32(f"{dtype}-{bands}".encode()))
    shape = (bands, HEIGHT, WIDTH)
    if smooth:
        b, y, x = np.mgrid[0:bands, 0:HEIGHT, 0:WIDTH]
        data = ((x * 5 + y * 3 + b * 70) % 256).astype(dtype)
    elif dtype.startswith("float"):
        data = rng.normal(0, 1000, shape).astype(dtype)
        data.flat[0] = np.nan
        data.flat[1] = -0.0
        data.flat[2] = np.inf
    else:
        info = np.iinfo(dtype)
        data = rng.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)
    path = OUT / f"src_{dtype}_{bands}{'_smooth' if smooth else ''}.bsq"
    envi_dtype = "float64" if dtype == "float16" else dtype
    data.astype(envi_dtype).astype("<" + np.dtype(envi_dtype).str[1:]).tofile(path)
    path.with_suffix(".hdr").write_text(
        f"ENVI\nsamples = {WIDTH}\nlines = {HEIGHT}\nbands = {bands}\nheader offset = 0\n"
        f"file type = ENVI Standard\ndata type = {ENVI_TYPES[envi_dtype]}\n"
        "interleave = bsq\nbyte order = 0\n"
    )
    return path


def gdal(*args: str) -> None:
    subprocess.run(["gdal_translate", "-q", *args], check=True)


def codecs(page, byteorder: str) -> list:
    """The Zarr codec list for one TIFF page, as a manifest builder would write it."""
    tags = page.tags
    compression = tags["Compression"].value
    predictor = tags["Predictor"].value if "Predictor" in tags else 1
    if compression == 7:
        photometric = {1: "GRAYSCALE", 2: "RGB", 6: "YCbCr"}[tags["PhotometricInterpretation"].value]
        configuration = {"colorspace_jpeg": photometric}
        if photometric == "YCbCr":
            # TIFF readers want RGB; without colorspace_data imagecodecs
            # would return the YCbCr components as stored.
            configuration["colorspace_data"] = "RGB"
        if "JPEGTables" in tags:
            configuration["tables"] = base64.b64encode(tags["JPEGTables"].value).decode()
        return [{"name": "imagecodecs_jpeg", "configuration": configuration}]
    if compression == 34887:
        return [{"name": "imagecodecs_lerc"}]
    tail = {
        8: {"name": "numcodecs.zlib", "configuration": {"level": 6}},
        5: {"name": "imagecodecs_lzw"},
    }[compression]
    endian = "little" if byteorder == "<" else "big"
    if predictor == 3:
        return [{"name": "imagecodecs_floatpred", "configuration": {"axis": -2, "dist": 1}}, tail]
    head = []
    if predictor == 2:
        head = [{"name": "imagecodecs_delta", "configuration": {"axis": -2, "dist": 1}}]
    return head + [{"name": "bytes", "configuration": {"endian": endian}}, tail]


def fixture(dtype: str, bands: int, predictor: int, interleave: str, endian: str, tiled: bool,
            compress: str = "DEFLATE", extra: tuple = (), tolerance: int = 0):
    name = f"{dtype}_{bands}b_p{predictor}_{interleave.lower()}_{endian.lower()}_{'tiled' if tiled else 'striped'}"
    if compress != "DEFLATE":
        name = f"{compress.lower()}_{name}" + "".join(
            "_" + e.split("=")[1].lower() for e in extra if e.startswith("PHOTOMETRIC"))
    tif = OUT / f"{name}.tif"
    layout = (
        ["-co", "TILED=YES", "-co", f"BLOCKXSIZE={TILE}", "-co", f"BLOCKYSIZE={TILE}"]
        if tiled
        else ["-co", f"BLOCKYSIZE={ROWS_PER_STRIP}"]
    )
    gdal(
        "-ot", {"float16": "Float16"}.get(dtype, dtype.capitalize().replace("Uint", "UInt")),
        "-co", f"COMPRESS={compress}", "-co", f"PREDICTOR={predictor}",
        "-co", f"INTERLEAVE={interleave}", "-co", f"ENDIANNESS={endian}",
        *[a for e in extra for a in ("-co", e)],
        *layout, str(source(dtype, bands, smooth=compress == "JPEG")), str(tif),
    )
    # GDAL's decode, as one uncompressed little-endian pixel-interleaved strip.
    expected = OUT / f"{name}.expected"
    plain = OUT / f"{name}.plain.tif"
    gdal("-co", "COMPRESS=NONE", "-co", "INTERLEAVE=PIXEL", "-co", "ENDIANNESS=LITTLE",
         "-co", f"BLOCKYSIZE={HEIGHT}", str(tif), str(plain))
    with tifffile.TiffFile(plain) as t:
        (offset,), (length,) = t.pages[0].dataoffsets, t.pages[0].databytecounts
    expected.write_bytes(plain.read_bytes()[offset:offset + length])
    plain.unlink()

    entry = describe(name, tif, dtype, bands, tiled, tolerance)
    if compress == "JPEG":
        check_jpeg_with_imagecodecs(entry, tif, expected)
    return entry


def check_jpeg_with_imagecodecs(entry, tif, expected):
    """imagecodecs, given the manifest's own codec configuration, decodes
    every tile to GDAL's pixels (within the JPEG tolerance)."""
    configuration = entry["codecs"][0]["configuration"]
    tables = base64.b64decode(configuration["tables"]) if "tables" in configuration else None
    data = tif.read_bytes()
    want = np.frombuffer(expected.read_bytes(), np.uint8).reshape(HEIGHT, WIDTH, entry["bands"])
    for tile in entry["tiles"]:
        got = imagecodecs.jpeg_decode(
            data[tile["offset"]:tile["offset"] + tile["length"]], tables=tables,
            colorspace=configuration.get("colorspace_jpeg"),
            outcolorspace=configuration.get("colorspace_data"))
        got = got.reshape(tile["shape"][0], tile["shape"][1], -1)
        y, x = tile["y"], tile["x"]
        h, w = min(got.shape[0], HEIGHT - y), min(got.shape[1], WIDTH - x)
        ref = want[y:y + h, x:x + w, tile["band"]:tile["band"] + got.shape[2]]
        worst = np.abs(got[:h, :w].astype(int) - ref.astype(int)).max()
        assert worst <= JPEG_TOLERANCE, f"{entry['name']}: imagecodecs differs from GDAL by {worst}"


def describe(name: str, tif: pathlib.Path, dtype: str, bands: int, tiled: bool, tolerance: int):
    """The manifest entry: tile byte ranges, chunk shapes and codec list."""
    with tifffile.TiffFile(tif) as t:
        page = t.pages[0]
        chunky = page.planarconfig == 1
        samples = bands if chunky else 1
        th = page.tilelength if tiled else page.rowsperstrip
        tw = page.tilewidth if tiled else WIDTH
        ny, nx = -(-HEIGHT // th), -(-WIDTH // tw)
        tiles = []
        for i, (offset, length) in enumerate(zip(page.dataoffsets, page.databytecounts)):
            band, j = divmod(i, ny * nx) if not chunky else (0, i)
            ty, tx = divmod(j, nx)
            # Tiles are always full size; the last strip holds only the rows left.
            rows = th if tiled else min(th, HEIGHT - ty * th)
            shape = [rows, tw, samples] if chunky else [rows, tw]
            tiles.append({"offset": offset, "length": length, "band": band,
                          "y": ty * th, "x": tx * tw, "shape": shape})
        chain = codecs(page, t.byteorder)
    if not chunky:
        for codec in chain:
            if codec["name"] in ("imagecodecs_delta", "imagecodecs_floatpred"):
                codec["configuration"]["axis"] = -1
    return {"name": name, "data_type": ZARR_TYPES[dtype], "height": HEIGHT, "width": WIDTH,
            "bands": bands, "codecs": chain, "tiles": tiles, "tolerance": tolerance}


def lerc_fixture(dtype: str, bands: int, planar: bool, wrapper):
    """Lossless LERC, written by tifffile with Esri's library (this GDAL build
    has no LERC codec). Expected pixels are imagecodecs' decode, which is not
    the source: LERC stores NaN as an invalid pixel that decodes to -FLT_MAX."""
    name = f"lerc_{wrapper or 'raw'}_{dtype}_{bands}b_{'band' if planar else 'pixel'}"
    data = np.fromfile(source(dtype, bands), dtype="<" + np.dtype(dtype).str[1:])
    data = data.reshape(bands, HEIGHT, WIDTH).transpose(1, 2, 0)  # [y, x, band]
    tif = OUT / f"{name}.tif"
    args = {"compression": wrapper} if wrapper else {}
    # tifffile takes band-separate data as [band, y, x].
    tifffile.imwrite(tif, data.transpose(2, 0, 1) if planar else data, tile=(TILE, TILE), compression="lerc", compressionargs=args,
                     planarconfig="separate" if planar else "contig", photometric="minisblack")
    decoded = tifffile.imread(tif).reshape(HEIGHT, WIDTH, bands) if not planar else \
        tifffile.imread(tif).transpose(1, 2, 0)
    (OUT / f"{name}.expected").write_bytes(np.ascontiguousarray(decoded).astype(data.dtype).tobytes())
    return describe(name, tif, dtype, bands, tiled=True, tolerance=0)


def chunk_cases() -> list:
    """Single chunks where this crate must decode as imagecodecs does, or fail."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:16, 0:16]
    rgb = np.stack([(x * 9 + y * 4) % 256, (x * 3 + y * 11) % 256, (x * y) % 256], -1).astype(np.uint8)
    gray = rgb[..., 0].copy()
    cases = []

    def case(name, chunk, codecs, data_type, shape, expected=None, tolerance=0):
        (OUT / f"case_{name}.bin").write_bytes(chunk)
        if expected is not None:
            (OUT / f"case_{name}.expected").write_bytes(np.ascontiguousarray(expected).tobytes())
        cases.append({"name": name, "codecs": codecs, "data_type": data_type, "shape": shape,
                      "error": expected is None, "tolerance": tolerance})

    jpeg = lambda cfg: [{"name": "imagecodecs_jpeg", "configuration": cfg}]
    # A JFIF YCbCr stream: no configuration converts to RGB; colorspace_jpeg
    # YCbCr alone (or with colorspace_data YCbCr) returns the stored YCbCr.
    jfif = imagecodecs.jpeg_encode(rgb, level=95)
    case("jpeg_jfif_default", jfif, jpeg({}), "uint8", [16, 16, 3],
         imagecodecs.jpeg_decode(jfif), JPEG_TOLERANCE)
    case("jpeg_ycbcr_raw", jfif, jpeg({"colorspace_jpeg": "YCbCr"}), "uint8", [16, 16, 3],
         imagecodecs.jpeg_decode(jfif, colorspace="YCBCR"), JPEG_TOLERANCE)
    case("jpeg_ycbcr_to_ycbcr", jfif, jpeg({"colorspace_jpeg": "YCbCr", "colorspace_data": "YCbCr"}),
         "uint8", [16, 16, 3], imagecodecs.jpeg_decode(jfif, colorspace="YCBCR", outcolorspace="YCBCR"),
         JPEG_TOLERANCE)
    case("jpeg_ycbcr_to_rgb", jfif, jpeg({"colorspace_jpeg": "YCbCr", "colorspace_data": "RGB"}),
         "uint8", [16, 16, 3], imagecodecs.jpeg_decode(jfif, colorspace="YCBCR", outcolorspace="RGB"),
         JPEG_TOLERANCE)
    # An Adobe-marked RGB stream: the markers say RGB, so nothing converts.
    adobe = imagecodecs.jpeg_encode(rgb, level=95, colorspace="RGB", outcolorspace="RGB")
    for name, cfg in [("default", {}), ("data_rgb", {"colorspace_data": "RGB"})]:
        case(f"jpeg_adobe_rgb_{name}", adobe, jpeg(cfg), "uint8", [16, 16, 3],
             imagecodecs.jpeg_decode(adobe), JPEG_TOLERANCE)
    grey = imagecodecs.jpeg_encode(gray, level=95)
    case("jpeg_gray", grey, jpeg({"colorspace_jpeg": "GRAYSCALE"}), "uint8", [16, 16],
         imagecodecs.jpeg_decode(grey), JPEG_TOLERANCE)
    # Errors: CMYK, a colour space the stream can't have, a frame that is
    # not the chunk's shape (even with the same byte count).
    cmyk = imagecodecs.jpeg_encode(np.dstack([rgb, gray]), level=95, colorspace="CMYK", outcolorspace="CMYK")
    case("jpeg_cmyk", cmyk, jpeg({}), "uint8", [16, 16, 4])
    case("jpeg_gray_config_rgb_stream", jfif, jpeg({"colorspace_jpeg": "GRAYSCALE"}), "uint8", [16, 16])
    # Length-1 axes, as in a [band, y, x] or [time, y, x, c] array chunked by 1.
    case("jpeg_gray_leading_axis", grey, jpeg({"colorspace_jpeg": "GRAYSCALE"}), "uint8", [1, 16, 16, 1],
         imagecodecs.jpeg_decode(grey), JPEG_TOLERANCE)
    case("jpeg_ycbcr_to_rgb_leading_axis", jfif, jpeg({"colorspace_jpeg": "YCbCr", "colorspace_data": "RGB"}),
         "uint8", [1, 16, 16, 3], imagecodecs.jpeg_decode(jfif, colorspace="YCBCR", outcolorspace="RGB"),
         JPEG_TOLERANCE)
    case("jpeg_wrong_shape", grey, jpeg({}), "uint8", [8, 32])
    case("jpeg_wrong_shape_leading_axis", jfif, jpeg({}), "uint8", [3, 16, 16])
    case("jpeg_too_small_chunk", jfif, jpeg({}), "uint8", [4, 4, 3])

    # LZW that inflates far past the chunk.
    case("lzw_overlong", imagecodecs.lzw_encode(bytes(1 << 16)),
         [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "imagecodecs_lzw"}],
         "uint8", [16])

    lerc = [{"name": "imagecodecs_lerc"}]
    ints = rng.integers(-1000, 1000, (16, 16)).astype(np.int32)
    blob = imagecodecs.lerc_encode(ints)
    case("lerc_int32", blob, lerc, "int32", [16, 16], imagecodecs.lerc_decode(blob))
    case("lerc_int32_as_float32", blob, lerc, "float32", [16, 16])
    case("lerc_int32_as_int16", blob, lerc, "int16", [16, 32])
    planar = rng.normal(0, 10, (3, 16, 16)).astype(np.float32)
    blob = imagecodecs.lerc_encode(planar, planar=True)
    case("lerc_bands_planar", blob, lerc, "float32", [3, 16, 16], imagecodecs.lerc_decode(blob))
    case("lerc_bands_as_interleaved", blob, lerc, "float32", [16, 16, 3])
    return cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()
    entries = []
    cases = [("uint8", 1), ("uint8", 3), ("uint16", 3), ("int32", 2), ("int64", 1),
             ("float16", 1), ("float32", 3), ("float64", 2)]
    for dtype, bands in cases:
        predictors = [2, 3] if dtype.startswith("float") else [2]
        for predictor in predictors:
            for interleave in ["PIXEL", "BAND"] if bands > 1 else ["PIXEL"]:
                for endian in ["LITTLE", "BIG"]:
                    for tiled in [True, False]:
                        entries.append(fixture(dtype, bands, predictor, interleave, endian, tiled))
    # Four-band pixel-interleaved tiles, as NAIP stores them.
    for dtype, predictor in [("uint8", 1), ("uint8", 2), ("uint16", 2)]:
        entries.append(fixture(dtype, 4, predictor, "PIXEL", "LITTLE", True))
    # Other compressions: LZW, JPEG with shared tables, lossless LERC.
    for dtype, bands, predictor, interleave in [("uint16", 3, 2, "PIXEL"), ("float32", 3, 3, "BAND"),
                                               ("uint8", 1, 1, "PIXEL")]:
        for tiled in [True, False]:
            entries.append(fixture(dtype, bands, predictor, interleave, "LITTLE", tiled, "LZW"))
    for photometric, bands, interleave in [("YCBCR", 3, "PIXEL"), ("RGB", 3, "PIXEL"),
                                           ("MINISBLACK", 1, "PIXEL"), ("MINISBLACK", 3, "BAND")]:
        entries.append(fixture("uint8", bands, 1, interleave, "LITTLE", True, "JPEG",
                               (f"PHOTOMETRIC={photometric}",), tolerance=JPEG_TOLERANCE))
    for wrapper in [None, "deflate", "zstd"]:
        for dtype, bands, planar in [("float32", 3, False), ("uint16", 1, False), ("int32", 2, True)]:
            entries.append(lerc_fixture(dtype, bands, planar, wrapper))
    for path in OUT.glob("src_*"):
        path.unlink()
    (OUT / "manifest.json").write_text(json.dumps(entries, indent=1) + "\n")
    (OUT / "cases.json").write_text(json.dumps(chunk_cases(), indent=1) + "\n")
    print(f"{len(entries)} fixtures, {sum(p.stat().st_size for p in OUT.iterdir())} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
