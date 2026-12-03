//! A dense square `f32` matrix, row-major. Used for the association weights
//! `W` (symmetric) and the forward links `F` (not symmetric).

use serde::{Deserialize, Serialize};

/// Dense `n × n` matrix of `f32`, stored row by row.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mat32 {
    n: usize,
    data: Vec<f32>,
}

impl Mat32 {
    /// All zeros.
    pub fn zeros(n: usize) -> Self {
        Mat32 { n, data: vec![0.0; n * n] }
    }

    /// Wrap row-major data; `None` if the length is not `n²`.
    pub fn from_vec(n: usize, data: Vec<f32>) -> Option<Self> {
        (n.checked_mul(n) == Some(data.len())).then_some(Mat32 { n, data })
    }

    /// Build from a function of `(row, column)`.
    pub fn from_fn(n: usize, f: impl Fn(usize, usize) -> f32) -> Self {
        let mut m = Mat32::zeros(n);
        for i in 0..n {
            for j in 0..n {
                m.data[i * n + j] = f(i, j);
            }
        }
        m
    }

    /// The dimension `n`.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Entry `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.n + j]
    }

    /// Set entry `(i, j)`.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f32) {
        self.data[i * self.n + j] = v;
    }

    /// Row `i` as a slice.
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    /// The raw row-major data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// `W_ij == W_ji` for every pair.
    pub fn is_symmetric(&self) -> bool {
        (0..self.n).all(|i| (0..i).all(|j| self.get(i, j) == self.get(j, i)))
    }

    /// Every diagonal entry is exactly zero.
    pub fn zero_diagonal(&self) -> bool {
        (0..self.n).all(|i| self.get(i, i) == 0.0)
    }

    /// No NaN or infinity.
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    /// Copy the rows and columns listed in `keep` into a smaller matrix.
    pub fn select(&self, keep: &[usize]) -> Mat32 {
        Mat32::from_fn(keep.len(), |a, b| self.get(keep[a], keep[b]))
    }
}
