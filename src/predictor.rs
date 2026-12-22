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
    /// The layout of a chunk of `shape` differenced along `axis` (already normalised).
    pub fn new(shape: &[u64], axis: usize) -> Self {
        let product = |dims: &[u64]| dims.iter().map(|&d| d as usize).product::<usize>();
        Self {
            rows: product(&shape[..axis]),
            x: shape[axis] as usize,
            s: product(&shape[axis + 1..]),
        }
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

// Adapted from async-tiff `rev_hpredict_row`, keyed on element size.
fn rev_hpredict_row(row: &mut [u8], size: usize, samples: usize) {
    match size {
        1 => {
            for i in samples..row.len() {
                row[i] = row[i].wrapping_add(row[i - samples]);
            }
        }
        2 => {
            for i in (samples * 2..row.len()).step_by(2) {
                let v = u16::from_ne_bytes(row[i..][..2].try_into().unwrap());
                let p = u16::from_ne_bytes(row[i - 2 * samples..][..2].try_into().unwrap());
                row[i..][..2].copy_from_slice(&v.wrapping_add(p).to_ne_bytes());
            }
        }
        4 => {
            for i in (samples * 4..row.len()).step_by(4) {
                let v = u32::from_ne_bytes(row[i..][..4].try_into().unwrap());
                let p = u32::from_ne_bytes(row[i - 4 * samples..][..4].try_into().unwrap());
                row[i..][..4].copy_from_slice(&v.wrapping_add(p).to_ne_bytes());
            }
        }
        8 => {
            for i in (samples * 8..row.len()).step_by(8) {
                let v = u64::from_ne_bytes(row[i..][..8].try_into().unwrap());
                let p = u64::from_ne_bytes(row[i - 8 * samples..][..8].try_into().unwrap());
                row[i..][..8].copy_from_slice(&v.wrapping_add(p).to_ne_bytes());
            }
        }
        _ => unreachable!("element size {size} is rejected when the codec is built"),
    }
}

// The inverse of `rev_hpredict_row`: walk right to left so each difference
// uses the original left neighbour.
fn hpredict_row(row: &mut [u8], size: usize, samples: usize) {
    match size {
        1 => {
            for i in (samples..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - samples]);
            }
        }
        2 => {
            for i in (samples * 2..row.len()).step_by(2).rev() {
                let v = u16::from_ne_bytes(row[i..][..2].try_into().unwrap());
                let p = u16::from_ne_bytes(row[i - 2 * samples..][..2].try_into().unwrap());
                row[i..][..2].copy_from_slice(&v.wrapping_sub(p).to_ne_bytes());
            }
        }
        4 => {
            for i in (samples * 4..row.len()).step_by(4).rev() {
                let v = u32::from_ne_bytes(row[i..][..4].try_into().unwrap());
                let p = u32::from_ne_bytes(row[i - 4 * samples..][..4].try_into().unwrap());
                row[i..][..4].copy_from_slice(&v.wrapping_sub(p).to_ne_bytes());
            }
        }
        8 => {
            for i in (samples * 8..row.len()).step_by(8).rev() {
                let v = u64::from_ne_bytes(row[i..][..8].try_into().unwrap());
                let p = u64::from_ne_bytes(row[i - 8 * samples..][..8].try_into().unwrap());
                row[i..][..8].copy_from_slice(&v.wrapping_sub(p).to_ne_bytes());
            }
        }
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
        for i in layout.s..input.len() {
            input[i] = input[i].wrapping_add(input[i - layout.s]);
        }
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
        for i in (layout.s..output.len()).rev() {
            output[i] = output[i].wrapping_sub(output[i - layout.s]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_round_trip_interleaved() {
        let layout = RowLayout::new(&[3, 5, 2], 1);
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
        let layout = RowLayout::new(&[2, 3, 2], 1);
        let mut buffer = vec![1, 10, 1, 1, 1, 1, 5, 50, 1, 1, 1, 1];
        delta_decode(&mut buffer, 1, layout);
        assert_eq!(buffer, vec![1, 10, 2, 11, 3, 12, 5, 50, 6, 51, 7, 52]);
    }

    #[test]
    fn floatpred_round_trip() {
        for (shape, axis) in [(vec![4u64, 7, 3], 1usize), (vec![5, 9], 1), (vec![1, 1], 1)] {
            let layout = RowLayout::new(&shape, axis);
            for size in [2, 4, 8] {
                let original: Vec<u8> = (0..layout.samples() * size)
                    .map(|i| (i * 53 % 241) as u8)
                    .collect();
                let mut encoded = floatpred_encode(&original, size, layout);
                assert_eq!(floatpred_decode(&mut encoded, size, layout), original);
            }
        }
    }
}
