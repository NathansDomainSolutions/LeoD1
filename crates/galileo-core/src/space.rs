//! The Galileo space [Woelfel & Fink 1980, ch. 4].
//!
//! The Hebbian links `W` have no self-links (zero diagonal). Each concept's
//! diagonal, its squared vector length, is computed from the links by
//! Huey's rule: eigendecompose `W` and set `S_ii = Σ_k |λ_k| v_ik²`. With
//! the off-diagonal links as measured, `S` is the scalar-product matrix, and
//! Woelfel's triangle rule gives the squared distances
//! `d²(i,j) = S_ii + S_jj − 2 S_ij` (times the fixed criterion unit); a
//! negative `d²` is an imaginary distance and is kept. Classical (Torgerson)
//! scaling of the signed squared distances gives the coordinates, and the
//! *full* spectrum is kept: negative eigenvalues give imaginary axes, and
//! squared distances are `Σ_real Δ² − Σ_imaginary Δ²`.
//!
//! Why this space can curve: a diagonal measured while reading makes `S` a
//! sum of outer products `a aᵀ`, positive semidefinite, so its map is always
//! flat. The computed diagonal is not tied to the links that way, so the
//! links' own disagreements show up as imaginary axes. Nothing taken from the
//! data rescales anything (CLAUDE.md §2).

use crate::mat::Mat32;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Points in a set of axes: `n × dims`, row-major.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Coords {
    /// Number of points.
    pub n: usize,
    /// Number of axes.
    pub dims: usize,
    /// Row-major values.
    pub data: Vec<f64>,
}

impl Coords {
    /// All zeros.
    pub fn zeros(n: usize, dims: usize) -> Self {
        Coords { n, dims, data: vec![0.0; n * dims] }
    }

    /// Build from rows of equal length (`dims` is needed when `rows` is empty).
    pub fn from_rows(rows: &[Vec<f64>], dims: usize) -> Self {
        let mut c = Coords::zeros(rows.len(), dims);
        for (i, r) in rows.iter().enumerate() {
            c.row_mut(i).copy_from_slice(&r[..dims]);
        }
        c
    }

    /// Point `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.dims..(i + 1) * self.dims]
    }

    /// Point `i`, mutable.
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.dims..(i + 1) * self.dims]
    }
}

/// `sign(x) · √|x|`: a signed squared distance as a signed distance. A
/// negative value is an imaginary distance (`d² < 0`), kept, not clipped.
pub fn signed_sqrt(x: f64) -> f64 {
    x.signum() * x.abs().sqrt()
}

/// Positions in the Galileo space on **every** axis. The first `real_dims`
/// axes are real; the rest are imaginary, stored as the coefficient of `i`.
/// The metric is the space's signature, `g = +1` on real axes and `−1` on
/// imaginary axes: `⟨a, b⟩ = Σ_real a·b − Σ_imaginary a·b` (eq. 9.6), so the
/// squared distance `Σ_real Δ² − Σ_imaginary Δ²` can be negative.
///
/// These geometric imaginary axes are not oscillator phase and not the skew
/// part of the links: those have their own types.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Points {
    /// All coordinates: real axes first, then imaginary parts.
    pub coords: Coords,
    /// How many of the leading axes are real.
    pub real_dims: usize,
}

impl Points {
    /// Join real and imaginary coordinates of the same concepts.
    pub fn join(real: &Coords, imag: &Coords) -> Points {
        let n = real.n.max(imag.n);
        let dims = real.dims + imag.dims;
        let mut coords = Coords::zeros(n, dims);
        for i in 0..n {
            let row = coords.row_mut(i);
            if i < real.n {
                row[..real.dims].copy_from_slice(real.row(i));
            }
            if i < imag.n {
                row[real.dims..].copy_from_slice(imag.row(i));
            }
        }
        Points { coords, real_dims: real.dims }
    }

    /// Number of points.
    pub fn n(&self) -> usize {
        self.coords.n
    }

    /// Number of axes, real and imaginary.
    pub fn dims(&self) -> usize {
        self.coords.dims
    }

    /// Number of imaginary axes.
    pub fn imag_dims(&self) -> usize {
        self.coords.dims - self.real_dims
    }

    /// Point `i`, every axis.
    pub fn row(&self, i: usize) -> &[f64] {
        self.coords.row(i)
    }

    /// Point `i`, mutable.
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        self.coords.row_mut(i)
    }

    /// The signature of axis `k`: `+1` real, `−1` imaginary.
    pub fn sign(&self, k: usize) -> f64 {
        if k < self.real_dims {
            1.0
        } else {
            -1.0
        }
    }

    /// The signed scalar product `⟨a, b⟩ = Σ g_k a_k b_k` (eq. 9.6).
    pub fn dot(&self, a: &[f64], b: &[f64]) -> f64 {
        let r = self.real_dims.min(a.len()).min(b.len());
        let real: f64 = a[..r].iter().zip(&b[..r]).map(|(x, y)| x * y).sum();
        let imag: f64 = a[r..].iter().zip(&b[r..]).map(|(x, y)| x * y).sum();
        real - imag
    }

    /// Signed squared distance between point `i` and an arbitrary point `p`.
    pub fn dist2_to(&self, i: usize, p: &[f64]) -> f64 {
        let d: Vec<f64> = self.row(i).iter().zip(p).map(|(a, b)| a - b).collect();
        self.dot(&d, &d)
    }

    /// Signed squared distance between two points (negative: imaginary).
    pub fn dist2(&self, i: usize, j: usize) -> f64 {
        self.dist2_to(i, self.row(j))
    }

    /// Signed distance `sign(d²)·√|d²|` between two points.
    pub fn distance(&self, i: usize, j: usize) -> f64 {
        signed_sqrt(self.dist2(i, j))
    }

    /// Signed squared distance between two arbitrary points.
    pub fn dist2_between(&self, a: &[f64], b: &[f64]) -> f64 {
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        self.dot(&d, &d)
    }

    /// The real axes alone.
    pub fn real(&self) -> Coords {
        let rows: Vec<Vec<f64>> = (0..self.n()).map(|i| self.row(i)[..self.real_dims].to_vec()).collect();
        Coords::from_rows(&rows, self.real_dims)
    }

    /// The imaginary axes alone (coefficients of `i`).
    pub fn imag(&self) -> Coords {
        let rows: Vec<Vec<f64>> = (0..self.n()).map(|i| self.row(i)[self.real_dims..].to_vec()).collect();
        Coords::from_rows(&rows, self.imag_dims())
    }
}

/// Why the space could not be computed.
#[derive(Debug, Error, PartialEq)]
pub enum SpaceError {
    /// The eigensolver did not converge.
    #[error("eigendecomposition did not converge")]
    NoConvergence,
    /// The distance matrix has the wrong size or non-finite values.
    #[error("distance matrix must be n × n and finite")]
    BadDistances,
}

/// A Galileo space: eigenvalues and real/imaginary coordinates.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Space {
    /// The full spectrum, descending, exactly as returned by the full eigensolver.
    pub eigenvalues: Vec<f64>,
    /// Coordinates on the real axes (positive eigenvalues, largest first).
    pub real: Coords,
    /// Imaginary parts on the imaginary axes (negative eigenvalues, largest
    /// magnitude first). Coordinate `k` of point `i` is `i · imag[i][k]`.
    pub imag: Coords,
}

/// Signed squared Galileo distances from the links `w` (symmetric `n × n`,
/// row-major; any diagonal is ignored), and each concept's computed squared
/// length `S_ii` (see [`lengths`]). `criterion` is the fixed unit.
pub fn squared_distances(w: &[f64], n: usize, criterion: f64) -> Result<(Vec<f64>, Vec<f64>), SpaceError> {
    let len2 = lengths(w, n)?;
    let mut s: Vec<f64> = w.iter().map(|x| x * criterion).collect();
    for i in 0..n {
        s[i * n + i] = len2[i] * criterion;
    }
    Ok((triangle(&s, n), len2))
}

/// Huey's computed diagonal (`export_S`, without its square root):
/// eigendecompose the links with a zero diagonal and take
/// `S_ii = Σ_k |λ_k| v_ik²`, each concept's squared vector length.
///
/// A concept with no links at all (an all-zero row and column) is decoupled
/// from the rest: its length is exactly 0 and the other concepts' spectrum is
/// unchanged, so the eigendecomposition runs on the linked concepts only.
/// This is exact, not an approximation; it also keeps the solver away from
/// the hugely degenerate zero eigenvalue a large never-fired vocabulary
/// creates (faer reports `NoConvergence` there). A solver failure is an
/// error, never silent zeros.
pub fn lengths(w: &[f64], n: usize) -> Result<Vec<f64>, SpaceError> {
    let live: Vec<usize> = (0..n).filter(|&i| (0..n).any(|j| j != i && w[i * n + j] != 0.0)).collect();
    let k = live.len();
    let mut out = vec![0.0; n];
    if k == 0 {
        return Ok(out);
    }
    let sub: Vec<f64> =
        live.iter().flat_map(|&i| live.iter().map(move |&j| (i, j))).map(|(i, j)| if i == j { 0.0 } else { w[i * n + j] }).collect();
    let (vals, vecs) = crate::accel::current().symmetric_eigen(&sub, k).ok_or(SpaceError::NoConvergence)?;
    for (a, &i) in live.iter().enumerate() {
        out[i] = (0..k).map(|m| vals[m].abs() * vecs[m * k + a] * vecs[m * k + a]).sum();
    }
    Ok(out)
}

/// Woelfel's triangle rule on scalar products: `d²(i,j) = S_ii + S_jj − 2 S_ij`
/// (the law of cosines, `c² = a² + b² − 2ab·cos C`). Negative values are
/// imaginary distances and are kept.
pub fn triangle(s: &[f64], n: usize) -> Vec<f64> {
    let mut d2 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                d2[i * n + j] = s[i * n + i] + s[j * n + j] - 2.0 * s[i * n + j];
            }
        }
    }
    d2
}

/// The links thought spreads through, centred on their grand mean as Pony's
/// `norm` does (CATPAC 4: "subtract the grand mean from every entry to
/// center on zero"): `L_ij = W_ij − mean(W)`, the mean taken over all `n²`
/// entries. Below-average links become negative, inhibitory. Nothing is
/// divided. The diagonal is zero because a neuron does not feed itself while
/// spreading (Pony's `cycle` skips `j = k`).
pub fn centred_links(w: &Mat32) -> Mat32 {
    let n = w.n();
    if n == 0 {
        return Mat32::zeros(0);
    }
    let mean = w.data().iter().map(|&x| x as f64).sum::<f64>() / (n * n) as f64;
    Mat32::from_fn(n, |i, j| if i == j { 0.0 } else { (w.get(i, j) as f64 - mean) as f32 })
}

/// Woelfel's rule: "write yourself a little algorithm that takes your final
/// result and tries to regenerate your original data from it." How well the
/// coordinates on every axis rebuild the signed squared distances they came
/// from (`d̂² = Σ_real Δ² − Σ_imaginary Δ²`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoundTrip {
    /// Concept pairs checked (all pairs up to 700 concepts, a fixed sample above).
    pub pairs: usize,
    /// Largest error of the signed squared distances, every axis.
    pub max_error_sq: f64,
    /// The largest `|d²|` in the data: the scale the error is judged against.
    pub scale_sq: f64,
    /// Largest error in signed-distance units, `|σ̂ − σ|` with
    /// `σ = sign(d²)·√|d²|` (near-zero distances magnify float noise here).
    pub max_error: f64,
    /// Root-mean-square error in signed-distance units.
    pub rms_error: f64,
    /// Largest error in signed-distance units if the imaginary axes are thrown
    /// away (what non-metric and "Euclidean only" methods do). A diagnostic:
    /// the model never drops them.
    pub max_error_real_only: f64,
}

impl RoundTrip {
    /// Largest squared-distance error relative to the largest `|d²|`.
    pub fn relative(&self) -> f64 {
        if self.scale_sq > 0.0 {
            self.max_error_sq / self.scale_sq
        } else {
            self.max_error_sq
        }
    }

    /// Do the coordinates regenerate the data, to float precision (1e-8 of
    /// the largest squared distance)?
    pub fn passes(&self) -> bool {
        self.relative() <= 1e-8
    }
}

impl Space {
    /// Classical (Torgerson) MDS of distances (squared, then
    /// [`Space::from_squared`]).
    pub fn from_distances(d: &[f64], n: usize, tol: f64) -> Result<Space, SpaceError> {
        let d2: Vec<f64> = d.iter().map(|x| x * x).collect();
        Space::from_squared(&d2, n, tol)
    }

    /// Classical (Torgerson) MDS with the full spectrum (ch. 4) from signed
    /// squared distances (negative: imaginary): `B = −½ J D² J` (global
    /// double-centring), one eigendecomposition, coordinates `v · √|λ|`,
    /// positive eigenvalues on real axes and negative ones on imaginary axes.
    pub fn from_squared(d2: &[f64], n: usize, _tol: f64) -> Result<Space, SpaceError> {
        if d2.len() != n * n || d2.iter().any(|x| !x.is_finite()) {
            return Err(SpaceError::BadDistances);
        }
        if n == 0 {
            return Ok(Space::default());
        }
        let mut b: Vec<f64> = d2.to_vec();
        let row_mean: Vec<f64> = (0..n).map(|i| b[i * n..(i + 1) * n].iter().sum::<f64>() / n as f64).collect();
        let grand = row_mean.iter().sum::<f64>() / n as f64;
        for i in 0..n {
            for j in 0..n {
                b[i * n + j] = -0.5 * (b[i * n + j] - row_mean[i] - row_mean[j] + grand);
            }
        }
        let (s, u) = crate::accel::current().symmetric_eigen(&b, n).ok_or(SpaceError::NoConvergence)?;
        let u = |i: usize, k: usize| u[k * n + i];
        // Tolerances belong to the measurement report. Preserve even near-null
        // signed components; an exactly null axis has a zero coordinate column.
        let eigenvalues: Vec<f64> = s.iter().rev().copied().collect();
        let positive: Vec<usize> = (0..n).rev().filter(|&k| s[k] >= 0.0).collect();
        let negative: Vec<usize> = (0..n).filter(|&k| s[k] < 0.0).collect();
        let axes = |ks: &[usize]| {
            let mut c = Coords::zeros(n, ks.len());
            for (a, &k) in ks.iter().enumerate() {
                let root = s[k].abs().sqrt();
                // Deterministic sign: the largest component is positive.
                let big = (0..n).fold(0, |best, i| if u(i, k).abs() > u(best, k).abs() { i } else { best });
                let sign = if u(big, k) < 0.0 { -1.0 } else { 1.0 };
                for i in 0..n {
                    c.row_mut(i)[a] = sign * u(i, k) * root;
                }
            }
            c
        };
        Ok(Space { eigenvalues, real: axes(&positive), imag: axes(&negative) })
    }

    /// Number of concepts.
    pub fn n(&self) -> usize {
        self.real.n.max(self.imag.n)
    }

    /// The coordinates on every axis, real then imaginary, with the signature.
    pub fn points(&self) -> Points {
        Points::join(&self.real, &self.imag)
    }

    /// Warp factor (p. 160; `WARP = SREAL/STOT` in Pony's `BIGEIG`):
    /// `Σ positive eigenvalues / Σ all eigenvalues`. Exactly 1 for a
    /// Euclidean space; it grows as the space curves, and it is negative when
    /// the imaginary axes outweigh the real ones. Nothing clamps it: with no
    /// eigenvalues it is 1, and with `Σ = 0` but positive ones it is infinite.
    pub fn warp(&self) -> f64 {
        let pos: f64 = self.eigenvalues.iter().filter(|&&x| x > 0.0).sum();
        let all: f64 = self.eigenvalues.iter().sum();
        if all != 0.0 {
            pos / all
        } else if pos > 0.0 {
            f64::INFINITY
        } else {
            1.0
        }
    }

    /// Signed squared distance `Σ_real Δ² − Σ_imaginary Δ²`.
    pub fn dist2(&self, i: usize, j: usize) -> f64 {
        let sq = |c: &Coords| c.row(i).iter().zip(c.row(j)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
        sq(&self.real) - sq(&self.imag)
    }

    /// Rebuild the signed squared distances `d2` (n × n) from the coordinates
    /// on every axis and compare (see [`RoundTrip`]).
    pub fn round_trip(&self, d2: &[f64]) -> RoundTrip {
        let n = self.n();
        if n < 2 || d2.len() != n * n {
            return RoundTrip::default();
        }
        let sq = |c: &Coords, i: usize, j: usize| {
            if c.dims == 0 {
                0.0
            } else {
                c.row(i).iter().zip(c.row(j)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>()
            }
        };
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        if n <= 700 {
            for i in 0..n {
                for j in i + 1..n {
                    pairs.push((i, j));
                }
            }
        } else {
            let mut z: u64 = 0x2545_F491_4F6C_DD1D;
            for _ in 0..50_000 {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                let i = (z % n as u64) as usize;
                let j = ((z >> 32) % n as u64) as usize;
                if i != j {
                    pairs.push((i.min(j), i.max(j)));
                }
            }
        }
        let mut rt = RoundTrip { pairs: pairs.len(), ..RoundTrip::default() };
        let mut sum = 0.0f64;
        for &(i, j) in &pairs {
            let truth = d2[i * n + j];
            let real = sq(&self.real, i, j);
            let full = real - sq(&self.imag, i, j);
            rt.scale_sq = rt.scale_sq.max(truth.abs());
            rt.max_error_sq = rt.max_error_sq.max((full - truth).abs());
            let e = (signed_sqrt(full) - signed_sqrt(truth)).abs();
            rt.max_error = rt.max_error.max(e);
            sum += e * e;
            rt.max_error_real_only = rt.max_error_real_only.max((real.sqrt() - signed_sqrt(truth)).abs());
        }
        rt.rms_error = (sum / pairs.len().max(1) as f64).sqrt();
        rt
    }

    /// Counts of positive, negative and zero eigenvalues.
    pub fn spectrum_counts(&self) -> (usize, usize, usize) {
        let pos = self.eigenvalues.iter().filter(|&&x| x > 0.0).count();
        let neg = self.eigenvalues.iter().filter(|&&x| x < 0.0).count();
        (pos, neg, self.eigenvalues.len() - pos - neg)
    }
}

/// Per-concept inconsistency: the fraction of triangles containing the
/// concept that break the triangle inequality (`d_ab > d_ac + d_cb + tol`).
/// `d` holds signed distances; a triangle with an imaginary side
/// (negative entry) always counts as broken, since no flat triangle has one.
pub fn inconsistency(d: &[f64], n: usize, tol: f64) -> Vec<f64> {
    if n < 3 {
        return vec![0.0; n];
    }
    let triangles = ((n - 1) * (n - 2) / 2) as f64;
    crate::accel::current().broken_triangles(d, n, tol).into_iter().map(|c| c as f64 / triangles).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_fired_concepts_do_not_change_the_lengths() {
        // A 3-concept triangle of links, then the same with 40 unlinked concepts.
        let small = [0.0, 1.0, 2.0, 1.0, 0.0, 0.5, 2.0, 0.5, 0.0];
        let base = lengths(&small, 3).unwrap();
        let n = 43;
        let mut big = vec![0.0; n * n];
        for i in 0..3 {
            for j in 0..3 {
                big[i * n + j] = small[i * 3 + j];
            }
        }
        let wide = lengths(&big, n).unwrap();
        assert!((0..3).all(|i| (wide[i] - base[i]).abs() < 1e-12));
        assert!(wide[3..].iter().all(|&x| x == 0.0));
    }
}
