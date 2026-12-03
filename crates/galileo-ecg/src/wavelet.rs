//! The orthonormal Haar discrete wavelet transform, multi-level, exactly
//! invertible.
//!
//! Coefficient layout for `L` levels of a signal of length `n` (a multiple of
//! `2^L`): `[a_L | d_L | d_{L−1} | … | d_1]`, with `n / 2^j` detail
//! coefficients at level `j`. One step maps a pair `(x, y)` to
//! `((x + y)/√2, (x − y)/√2)`; that is a fixed orthonormal rotation (a
//! constant of the transform, not a normalisation taken from the data), so
//! the inverse is its transpose and energy is preserved.

use std::f64::consts::FRAC_1_SQRT_2;

/// Which band a coefficient belongs to: the approximation at the coarsest
/// level, or a detail level `1..=L`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    /// The approximation `a_L`.
    Approx,
    /// Detail coefficients `d_j`.
    Detail(usize),
}

/// Forward transform. Panics if `x.len()` is not a multiple of `2^levels`.
pub fn forward(x: &[f64], levels: usize) -> Vec<f64> {
    let n = x.len();
    assert!(n % (1 << levels) == 0, "length {n} is not a multiple of 2^{levels}");
    let mut out = x.to_vec();
    let mut len = n;
    let mut tmp = vec![0.0; n];
    for _ in 0..levels {
        let half = len / 2;
        for i in 0..half {
            let (a, b) = (out[2 * i], out[2 * i + 1]);
            tmp[i] = (a + b) * FRAC_1_SQRT_2;
            tmp[half + i] = (a - b) * FRAC_1_SQRT_2;
        }
        out[..len].copy_from_slice(&tmp[..len]);
        len = half;
    }
    out
}

/// Inverse transform of [`forward`].
pub fn inverse(c: &[f64], levels: usize) -> Vec<f64> {
    let n = c.len();
    let mut out = c.to_vec();
    let mut tmp = vec![0.0; n];
    let mut len = n >> levels;
    for _ in 0..levels {
        for i in 0..len {
            let (a, d) = (out[i], out[len + i]);
            tmp[2 * i] = (a + d) * FRAC_1_SQRT_2;
            tmp[2 * i + 1] = (a - d) * FRAC_1_SQRT_2;
        }
        len *= 2;
        out[..len].copy_from_slice(&tmp[..len]);
    }
    out
}

/// For coefficient `site` of a length-`n`, `levels`-level transform: its band,
/// and the half-open sample range it covers.
pub fn locate(site: usize, n: usize, levels: usize) -> (Band, std::ops::Range<usize>) {
    let coarse = n >> levels;
    if site < coarse {
        let w = 1 << levels;
        return (Band::Approx, site * w..(site + 1) * w);
    }
    // d_j occupies [n >> j, n >> (j − 1)).
    let j = (1..=levels).find(|&j| site >= n >> j && site < n >> (j - 1)).expect("site in range");
    let i = site - (n >> j);
    let w = 1 << j;
    (Band::Detail(j), i * w..(i + 1) * w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_undoes_forward_and_energy_is_kept() {
        let x: Vec<f64> = (0..64).map(|i| ((i * 37 % 11) as f64 - 5.0) * 0.3).collect();
        let c = forward(&x, 4);
        let y = inverse(&c, 4);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-12));
        let e = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>();
        assert!((e(&x) - e(&c)).abs() < 1e-9);
    }

    #[test]
    fn sites_tile_the_signal_once_per_band() {
        let (n, l) = (32, 3);
        assert_eq!(locate(0, n, l), (Band::Approx, 0..8));
        assert_eq!(locate(4, n, l), (Band::Detail(3), 0..8));
        assert_eq!(locate(8, n, l), (Band::Detail(2), 0..4));
        assert_eq!(locate(31, n, l), (Band::Detail(1), 30..32));
    }
}
