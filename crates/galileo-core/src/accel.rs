//! Where the heavy dense math runs: the CPU, or a GPU plugged in at startup.
//!
//! Firing and wiring (Hebbian learning) stays on the CPU: each window depends
//! on the one before, and only a few dozen neurons are active at a time, so
//! there is little parallel work in it. The *geometry* is different. Turning
//! links into a Galileo space is two big dense jobs, each `O(n³)` in the
//! number of neurons `n`:
//!
//! 1. the full symmetric eigendecomposition of classical scaling,
//! 2. scanning every triangle of concepts for broken triangle inequalities.
//!
//! These are exactly what GPUs are built for. An [`Accelerator`] runs them;
//! [`Cpu`] is always available, and the a GPU crate (the Delacroix `delacroix-gpu` crate is not forked here) installs a CUDA
//! accelerator with [`install`] when an NVIDIA GPU is present.

use rayon::prelude::*;
use std::sync::OnceLock;

/// Runs the dense `O(n³)` jobs of the Galileo space.
pub trait Accelerator: Send + Sync {
    /// A short description for the status bar ("CPU", "CUDA: RTX 4070").
    fn name(&self) -> String;

    /// Successful hardware jobs (eigensolves, triangle scans, Gram products), if CUDA is available.
    fn gpu_jobs(&self) -> Option<[usize; 3]> {
        None
    }

    /// Full eigendecomposition of a symmetric `n × n` row-major matrix:
    /// eigenvalues in ascending order and the eigenvectors as the columns of a
    /// column-major `n × n` matrix. `None` if the solver fails.
    fn symmetric_eigen(&self, matrix: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)>;

    /// For each concept, the number of triangles `(i, j, k)` containing it in
    /// which one side is longer than the other two together (by more than
    /// `tol`). `d` is an `n × n` row-major distance matrix.
    fn broken_triangles(&self, d: &[f64], n: usize, tol: f64) -> Vec<u64>;

    /// Signed scalar products of every pair of points on every axis:
    /// `G = X·g·Xᵀ` (row-major `n × n`), where `x` is row-major `n × dims` and
    /// `g = +1` on the first `real` axes, `−1` on the rest (the signature).
    fn signed_gram(&self, x: &[f64], n: usize, dims: usize, real: usize) -> Vec<f64> {
        cpu_signed_gram(x, n, dims, real)
    }
}

/// [`Accelerator::signed_gram`] on the CPU (one faer matrix product).
pub fn cpu_signed_gram(x: &[f64], n: usize, dims: usize, real: usize) -> Vec<f64> {
    let a = faer::Mat::<f64>::from_fn(n, dims, |i, k| x[i * dims + k]);
    let b = faer::Mat::<f64>::from_fn(n, dims, |i, k| if k < real { x[i * dims + k] } else { -x[i * dims + k] });
    let g = &a * b.transpose();
    let mut out = vec![0.0; n * n];
    out.par_chunks_mut(n.max(1)).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = g[(i, j)];
        }
    });
    out
}

/// The CPU accelerator: faer for the linear algebra, rayon for the scan.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu;

impl Accelerator for Cpu {
    fn name(&self) -> String {
        "CPU".into()
    }

    fn symmetric_eigen(&self, matrix: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        let m = faer::Mat::<f64>::from_fn(n, n, |i, j| matrix[i * n + j]);
        let evd = m.self_adjoint_eigen(faer::Side::Lower).ok()?;
        let (s, u) = (evd.S().column_vector(), evd.U());
        let values = (0..n).map(|k| s[k]).collect();
        let vectors = (0..n * n).map(|x| u[(x % n, x / n)]).collect();
        Some((values, vectors))
    }

    fn broken_triangles(&self, d: &[f64], n: usize, tol: f64) -> Vec<u64> {
        (0..n)
            .into_par_iter()
            .fold(
                || vec![0u64; n],
                |mut acc, i| {
                    let row_i = &d[i * n..(i + 1) * n];
                    for j in i + 1..n {
                        let (dij, row_j) = (row_i[j], &d[j * n..(j + 1) * n]);
                        // Zipped slices and a local count keep this loop vectorizable (SIMD,
                        // ~3x faster); the if-max equals f64::max because distances are finite.
                        let mut broken_ij = 0u64;
                        let ks = acc[j + 1..].iter_mut().zip(&row_i[j + 1..]).zip(&row_j[j + 1..]);
                        for ((acc_k, &dik), &djk) in ks {
                            let m = if dik > djk { dik } else { djk };
                            let longest = if dij > m { dij } else { m };
                            let broken = (2.0 * longest > dij + dik + djk + tol) as u64;
                            broken_ij += broken;
                            *acc_k += broken;
                        }
                        acc[i] += broken_ij;
                        acc[j] += broken_ij;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u64; n],
                |mut x, y| {
                    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                    x
                },
            )
    }
}

static INSTALLED: OnceLock<Box<dyn Accelerator>> = OnceLock::new();

/// Install an accelerator for the whole process (first call wins). Returns
/// `false` if one was already installed.
pub fn install(accelerator: Box<dyn Accelerator>) -> bool {
    INSTALLED.set(accelerator).is_ok()
}

/// The accelerator in use: the installed one, or the CPU.
pub fn current() -> &'static dyn Accelerator {
    static CPU: Cpu = Cpu;
    INSTALLED.get().map_or(&CPU as &dyn Accelerator, |a| a.as_ref())
}

/// Geometry backend and actual successful CUDA work in this process.
pub fn report() -> String {
    let device = current();
    match device.gpu_jobs() {
        Some([0, 0, 0]) => format!("CPU · {} available", device.name()),
        Some([e, t, g]) => format!("{} · GPU totals: {e} eigensolves, {t} scans, {g} products", device.name()),
        None => "CPU".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_reconstructs_matrix() {
        let m = [2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, -1.0];
        let (vals, vecs) = Cpu.symmetric_eigen(&m, 3).unwrap();
        assert!(vals.windows(2).all(|w| w[0] <= w[1]));
        for i in 0..3 {
            for j in 0..3 {
                let x: f64 = (0..3).map(|k| vecs[k * 3 + i] * vals[k] * vecs[k * 3 + j]).sum();
                assert!((x - m[i * 3 + j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn signed_gram_follows_the_signature() {
        // Two points, one real axis and one imaginary axis.
        let x = [1.0, 2.0, 3.0, 4.0];
        let g = cpu_signed_gram(&x, 2, 2, 1);
        assert_eq!(g, vec![1.0 - 4.0, 3.0 - 8.0, 3.0 - 8.0, 9.0 - 16.0]);
    }
}
