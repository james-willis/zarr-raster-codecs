//! TIFF predictor kernels on raw byte buffers.
//!
//! The decode loops are adapted from async-tiff's `src/predictor.rs`
//! (<https://github.com/developmentseed/async-tiff>, commit 53dbcaa), used
//! under its MIT licence: Copyright (c) 2018 PistonDevelopers, Copyright (c)
//! 2024 Development Seed. async-tiff keeps them crate-private; once they are
//! public these copies can go.
//!
//! Every kernel sees a chunk as `rows` independent rows of `x * s` samples:
//! `x` positions along the differencing axis, `s` interleaved samples per
//! position. Differencing runs between samples `s` apart and restarts at
//! every row, which is TIFF's rule for pixel-interleaved tiles
//! (PlanarConfiguration 1).

/// The geometry of a chunk as seen by a predictor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLayout {
    /// Number of independent rows: the product of the dimensions before the axis.
    pub rows: usize,
    /// Length of the differencing axis.
    pub x: usize,
    /// Interleaved samples per position: the product of the dimensions after the axis.
    pub s: usize,
}

impl RowLayout {
    /// The layout of a chunk of `shape` differenced along `axis` (already
    /// normalised), or `None` if the chunk's bytes, at 8 bytes an element,
    /// would overflow `usize`.
    pub fn new(shape: &[u64], axis: usize) -> Option<Self> {
        let product = |dims: &[u64]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        };
        let layout = Self {
            rows: product(&shape[..axis])?,
            x: usize::try_from(shape[axis]).ok()?,
            s: product(&shape[axis + 1..])?,
        };
        layout
            .rows
            .checked_mul(layout.x)?
            .checked_mul(layout.s)?
            .checked_mul(8)?;
        Some(layout)
    }

    /// Number of samples in one row.
    pub fn row_samples(&self) -> usize {
        self.x * self.s
    }

    /// Number of samples in the chunk.
    pub fn samples(&self) -> usize {
        self.rows * self.row_samples()
    }
}

/// Reverse horizontal differencing (TIFF Predictor 2) in place.
///
/// `buffer` holds native-endian elements of `size` bytes (1, 2, 4 or 8).
/// Floating-point elements are summed as same-width unsigned integers.
pub fn delta_decode(buffer: &mut [u8], size: usize, layout: RowLayout) {
    let row_bytes = layout.row_samples() * size;
    if row_bytes == 0 {
        return;
    }
    for row in buffer.chunks_exact_mut(row_bytes) {
        rev_hpredict_row(row, size, layout.s);
    }
}

/// Apply horizontal differencing (TIFF Predictor 2) in place.
pub fn delta_encode(buffer: &mut [u8], size: usize, layout: RowLayout) {
    let row_bytes = layout.row_samples() * size;
    if row_bytes == 0 {
        return;
    }
    for row in buffer.chunks_exact_mut(row_bytes) {
        hpredict_row(row, size, layout.s);
    }
}

/// An unsigned element the predictors sum and difference.
trait Element: Copy + Default {
    const SIZE: usize;
    fn read(bytes: &[u8]) -> Self;
    fn write(self, bytes: &mut [u8]);
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
}

macro_rules! element {
    ($t:ty) => {
        impl Element for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            #[inline(always)]
            fn read(bytes: &[u8]) -> Self {
                <$t>::from_ne_bytes(bytes.try_into().unwrap())
            }
            #[inline(always)]
            fn write(self, bytes: &mut [u8]) {
                bytes.copy_from_slice(&self.to_ne_bytes());
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
        }
    };
}
element!(u8);
element!(u16);
element!(u32);
element!(u64);

// Adapted from async-tiff `rev_hpredict_row` / `hpredict_row`. The running
// value of each interleaved sample stays in `prev` instead of being read
// back from the row just after it was written, which keeps the loop off
// store-to-load forwarding latency.
#[inline(always)]
fn undiff_fixed<T: Element, const S: usize>(row: &mut [u8]) {
    let mut prev = [T::default(); S];
    for pixel in row.chunks_exact_mut(S * T::SIZE) {
        for (k, bytes) in pixel.chunks_exact_mut(T::SIZE).enumerate() {
            prev[k] = T::read(bytes).add(prev[k]);
            prev[k].write(bytes);
        }
    }
}

#[inline(always)]
fn diff_fixed<T: Element, const S: usize>(row: &mut [u8]) {
    let mut prev = [T::default(); S];
    for pixel in row.chunks_exact_mut(S * T::SIZE) {
        for (k, bytes) in pixel.chunks_exact_mut(T::SIZE).enumerate() {
            let value = T::read(bytes);
            value.sub(prev[k]).write(bytes);
            prev[k] = value;
        }
    }
}

fn undiff_any<T: Element>(row: &mut [u8], s: usize) {
    let n = T::SIZE;
    for i in (s * n..row.len()).step_by(n) {
        let value = T::read(&row[i..i + n]).add(T::read(&row[i - s * n..i - s * n + n]));
        value.write(&mut row[i..i + n]);
    }
}

fn diff_any<T: Element>(row: &mut [u8], s: usize) {
    let n = T::SIZE;
    for i in (s * n..row.len()).step_by(n).rev() {
        let value = T::read(&row[i..i + n]).sub(T::read(&row[i - s * n..i - s * n + n]));
        value.write(&mut row[i..i + n]);
    }
}

/// Undo differencing between elements `s` apart in one row.
fn undiff<T: Element>(row: &mut [u8], s: usize) {
    match s {
        1 => undiff_fixed::<T, 1>(row),
        2 => undiff_fixed::<T, 2>(row),
        3 => undiff_fixed::<T, 3>(row),
        4 => undiff_fixed::<T, 4>(row),
        5 => undiff_fixed::<T, 5>(row),
        6 => undiff_fixed::<T, 6>(row),
        7 => undiff_fixed::<T, 7>(row),
        8 => undiff_fixed::<T, 8>(row),
        _ => undiff_any::<T>(row, s),
    }
}

/// Difference elements `s` apart in one row.
fn diff<T: Element>(row: &mut [u8], s: usize) {
    match s {
        1 => diff_fixed::<T, 1>(row),
        2 => diff_fixed::<T, 2>(row),
        3 => diff_fixed::<T, 3>(row),
        4 => diff_fixed::<T, 4>(row),
        5 => diff_fixed::<T, 5>(row),
        6 => diff_fixed::<T, 6>(row),
        7 => diff_fixed::<T, 7>(row),
        8 => diff_fixed::<T, 8>(row),
        _ => diff_any::<T>(row, s),
    }
}

fn rev_hpredict_row(row: &mut [u8], size: usize, samples: usize) {
    match size {
        1 => undiff::<u8>(row, samples),
        2 => undiff::<u16>(row, samples),
        4 => undiff::<u32>(row, samples),
        8 => undiff::<u64>(row, samples),
        _ => unreachable!("element size {size} is rejected when the codec is built"),
    }
}

fn hpredict_row(row: &mut [u8], size: usize, samples: usize) {
    match size {
        1 => diff::<u8>(row, samples),
        2 => diff::<u16>(row, samples),
        4 => diff::<u32>(row, samples),
        8 => diff::<u64>(row, samples),
        _ => unreachable!("element size {size} is rejected when the codec is built"),
    }
}

/// Reverse the floating-point predictor (TIFF Predictor 3).
///
/// `encoded` holds, per row, the byte planes of the row's samples, most
/// significant plane first, differenced byte by byte with stride `s`. It is
/// consumed as scratch space. The result is native-endian elements of `size`
/// bytes. The encoded stream does not depend on the file's byte order.
pub fn floatpred_decode(encoded: &mut [u8], size: usize, layout: RowLayout) -> Vec<u8> {
    let row_bytes = layout.row_samples() * size;
    let mut out = vec![0u8; encoded.len()];
    if row_bytes == 0 {
        return out;
    }
    for (input, output) in encoded
        .chunks_exact_mut(row_bytes)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        // Adapted from async-tiff `rev_predict_f16/f32/f64`, merged over the
        // element size.
        undiff::<u8>(input, layout.s);
        let plane = input.len() / size;
        for (i, sample) in output.chunks_exact_mut(size).enumerate() {
            for (b, byte) in sample.iter_mut().enumerate() {
                *byte = input[b * plane + i];
            }
            // The planes give big-endian bytes.
            if cfg!(target_endian = "little") {
                sample.reverse();
            }
        }
    }
    out
}

/// Apply the floating-point predictor (TIFF Predictor 3).
///
/// `decoded` holds native-endian elements of `size` bytes.
pub fn floatpred_encode(decoded: &[u8], size: usize, layout: RowLayout) -> Vec<u8> {
    let row_bytes = layout.row_samples() * size;
    let mut out = vec![0u8; decoded.len()];
    if row_bytes == 0 {
        return out;
    }
    let mut be = vec![0u8; size];
    for (input, output) in decoded
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        let plane = output.len() / size;
        for (i, sample) in input.chunks_exact(size).enumerate() {
            be.copy_from_slice(sample);
            if cfg!(target_endian = "little") {
                be.reverse();
            }
            for (b, &byte) in be.iter().enumerate() {
                output[b * plane + i] = byte;
            }
        }
        diff::<u8>(output, layout.s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_round_trip_interleaved() {
        let layout = RowLayout::new(&[3, 5, 2], 1).unwrap();
        for size in [1, 2, 4, 8] {
            let original: Vec<u8> = (0..layout.samples() * size)
                .map(|i| (i * 37 % 251) as u8)
                .collect();
            let mut buffer = original.clone();
            delta_encode(&mut buffer, size, layout);
            assert_ne!(buffer, original);
            delta_decode(&mut buffer, size, layout);
            assert_eq!(buffer, original, "size {size}");
        }
    }

    #[test]
    fn delta_restarts_every_row_and_strides_by_sample() {
        // Two rows of three RGB-like pixels of u8.
        let layout = RowLayout::new(&[2, 3, 2], 1).unwrap();
        let mut buffer = vec![1, 10, 1, 1, 1, 1, 5, 50, 1, 1, 1, 1];
        delta_decode(&mut buffer, 1, layout);
        assert_eq!(buffer, vec![1, 10, 2, 11, 3, 12, 5, 50, 6, 51, 7, 52]);
    }

    #[test]
    fn floatpred_round_trip() {
        for (shape, axis) in [(vec![4u64, 7, 3], 1usize), (vec![5, 9], 1), (vec![1, 1], 1)] {
            let layout = RowLayout::new(&shape, axis).unwrap();
            for size in [2, 4, 8] {
                let original: Vec<u8> = (0..layout.samples() * size)
                    .map(|i| (i * 53 % 241) as u8)
                    .collect();
                let mut encoded = floatpred_encode(&original, size, layout);
                assert_eq!(floatpred_decode(&mut encoded, size, layout), original);
            }
        }
    }

    #[test]
    fn unrolled_kernels_match_the_general_loop() {
        for size in [1, 2, 4, 8] {
            for s in 1..=10 {
                let row: Vec<u8> = (0..s * size * 7).map(|i| (i * 89 % 253) as u8).collect();
                let mut fast = row.clone();
                let mut slow = row.clone();
                rev_hpredict_row(&mut fast, size, s);
                match size {
                    1 => undiff_any::<u8>(&mut slow, s),
                    2 => undiff_any::<u16>(&mut slow, s),
                    4 => undiff_any::<u32>(&mut slow, s),
                    _ => undiff_any::<u64>(&mut slow, s),
                }
                assert_eq!(fast, slow, "undiff size {size} s {s}");
                hpredict_row(&mut fast, size, s);
                assert_eq!(fast, row, "diff size {size} s {s}");
            }
        }
    }

    #[test]
    fn oversized_shapes_have_no_layout() {
        assert!(RowLayout::new(&[1 << 32, 1 << 32], 1).is_none());
        assert!(RowLayout::new(&[u64::MAX], 0).is_none());
    }
}
