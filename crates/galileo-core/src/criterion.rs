//! The Galileo criterion pair as a fixed geometric ruler.
//!
//! Two anchor concepts (`NORMAL_SINUS` / `ANOMALY` for ECG, `BENIGN` /
//! `MALIGNANT` for imaging) sit in the map like any other concept. A new
//! sample is **placed** in the space by Gower's (1968) out-of-sample rule
//! for classical scaling (SPEC.md §10):
//!
//! 1. The sample is read as one more concept that fires at every position of
//!    the sample (as a reference fires its anchor): its links `w_s` to the
//!    concepts by the same tent kernel, nothing learned. Its squared length
//!    `S_ss` is Huey's computed diagonal of the links with the sample's row
//!    added, and its signed squared distances to the concepts are the
//!    triangle rule, `δ²_j = (S_ss + S_jj − 2 w_sj) × the criterion unit`.
//! 2. `b_j = −½ (δ²_j − r_j)`, with `r_j` the mean of row `j` of the map's
//!    `d²` (the sample's own constant terms drop out: the axes are centred).
//! 3. On every axis `k`, `x_k = Σ_j b_j c_jk / λ_k` with the **signed**
//!    eigenvalue `λ_k` and the concepts' coordinates `c_jk = u_jk √|λ_k|`.
//!    This inverts the coordinate basis `V |Λ|^½`; it rescales no data. A
//!    concept placed this way lands exactly on its own coordinates.
//!
//! Axes whose `|λ_k|` is at most `eigen_tolerance × max |λ|` are rounding
//! noise of zero eigenvalues (concepts that never fired are one point, and
//! a sample's spread over them has no direction in the map): the sample's
//! coordinate there is 0, as every concept's is, up to rounding. Dividing by
//! them would amplify rounding error, not measure anything. Every axis stays
//! in the map and in the distances.
//!
//! The readout is the raw signed squared distance `d²` to each anchor with
//! the space's signature. No sigmoid, no softmax, no probability. A sample
//! is flagged **ATYPICAL / NEEDS REVIEW** instead of being forced to a side
//! when
//!
//! * its `d²` to either anchor is negative (an imaginary distance: its
//!   offset from the anchor lies more along imaginary than real axes), or
//! * its distances to the two anchors and the anchors' own distance break
//!   the triangle inequality (no flat triangle has those sides).
//!
//! Otherwise the verdict is the nearer anchor, with both distances reported.
//!
//! **Why the sample is placed, not added as a concept.** With Huey's
//! computed diagonal and a zero-diagonal `W = Σ_k λ_k v_k v_kᵀ`, the
//! triangle-rule distance between any two concepts is
//! `d²(i,j) = Σ_k [ |λ_k|(v_ik² + v_jk²) − 2 λ_k v_ik v_jk ] ≥ Σ_k |λ_k| (|v_ik| − |v_jk|)² ≥ 0`.
//! Pairwise concept distances are therefore never imaginary, and a sample
//! and an anchor that never co-fired have `δ² = S_ss + S_aa`, which says
//! nothing. Placed by its distances to *all* concepts, the sample's `d²` to
//! an anchor is read from the geometry, and can be imaginary.

use crate::manifold::Manifold;
use crate::sensor::Event;
use serde::{Deserialize, Serialize};

/// Why a sample was not given a side.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Atypical {
    /// `d² < 0` to the named anchor(s): an imaginary distance.
    Imaginary(Vec<String>),
    /// The triangle (sample, anchor A, anchor B) is impossible in a flat space.
    Triangle,
}

/// The readout's verdict.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    /// Real distances, a valid triangle, nearer this anchor.
    Nearer(String),
    /// ATYPICAL / NEEDS REVIEW.
    Atypical(Atypical),
}

impl Verdict {
    /// Short text for reports.
    pub fn label(&self) -> String {
        match self {
            Verdict::Nearer(a) => a.clone(),
            Verdict::Atypical(Atypical::Imaginary(_)) => "ATYPICAL / NEEDS REVIEW (imaginary d²)".into(),
            Verdict::Atypical(Atypical::Triangle) => "ATYPICAL / NEEDS REVIEW (triangle)".into(),
        }
    }

    /// Is this the ATYPICAL flag?
    pub fn is_atypical(&self) -> bool {
        matches!(self, Verdict::Atypical(_))
    }
}

/// Everything the readout measured for one sample.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Readout {
    /// The sample's squared length `S_ss` (Huey's rule), unscaled.
    pub length2: f64,
    /// The direct triangle-rule `δ²` to the two anchors (`S_ss + S_aa − 2 w_sa`;
    /// a diagnostic, not the readout).
    pub direct_d2: [f64; 2],
    /// Axes the placement used (`|λ| > eigen_tolerance × max |λ|`).
    pub axes_used: usize,
    /// The sample's position on every axis (real axes first).
    pub position: Vec<f64>,
    /// Signed `d²` to the first and second anchor.
    pub d2: [f64; 2],
    /// Signed `d²` between the anchors: the ruler.
    pub d2_pair: f64,
    /// Does (sample, A, B) satisfy the triangle inequality (when all real)?
    pub triangle_holds: bool,
    /// The verdict.
    pub verdict: Verdict,
}

/// A criterion pair of anchors in a manifold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CriterionPair {
    /// Anchor indices (into `Manifold::anchors`): the pair `(A, B)`.
    pub anchors: [usize; 2],
}

impl CriterionPair {
    /// The pair named `a`, `b` in `m`.
    pub fn named(m: &Manifold, a: &str, b: &str) -> Option<CriterionPair> {
        Some(CriterionPair { anchors: [m.anchor_named(a)?, m.anchor_named(b)?] })
    }

    /// Read a sample against the ruler.
    pub fn read(&self, m: &Manifold, events: &[Event]) -> Readout {
        let cfg = &m.config;
        let n = m.n();
        let w_s = sample_links(m, events);
        // Huey's diagonal with the sample's row added.
        let mut aug = vec![0.0; (n + 1) * (n + 1)];
        for i in 0..n {
            aug[i * (n + 1)..i * (n + 1) + n].copy_from_slice(&m.w[i * n..(i + 1) * n]);
            aug[i * (n + 1) + n] = w_s[i];
            aug[n * (n + 1) + i] = w_s[i];
        }
        let length2 = crate::space::lengths(&aug, n + 1).expect("eigendecomposition of the links")[n];
        let delta2: Vec<f64> =
            (0..n).map(|j| cfg.criterion_distance * (length2 + m.lengths[j] - 2.0 * w_s[j])).collect();
        let position = gower(m, &delta2);
        let pts = &m.points;
        let [ia, ib] = self.anchors.map(|k| m.anchor(k) as usize);
        let direct_d2 = [delta2[ia], delta2[ib]];
        let lam_max = m.space.eigenvalues.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        let axes_used = m.space.eigenvalues.iter().filter(|x| x.abs() > cfg.eigen_tolerance * lam_max).count();
        let d2 = [pts.dist2_to(ia, &position), pts.dist2_to(ib, &position)];
        let d2_pair = pts.dist2(ia, ib);
        let tol = cfg.eigen_tolerance * cfg.criterion_distance;
        let all_real = d2.iter().all(|&x| x >= 0.0) && d2_pair >= 0.0;
        let triangle_holds = all_real && {
            let (da, db, dp) = (d2[0].sqrt(), d2[1].sqrt(), d2_pair.sqrt());
            da + db + tol >= dp && (da - db).abs() <= dp + tol
        };
        let names = |k: usize| m.anchors[self.anchors[k]].clone();
        let imaginary: Vec<String> = (0..2).filter(|&k| d2[k] < 0.0).map(names).collect();
        let verdict = if !imaginary.is_empty() {
            Verdict::Atypical(Atypical::Imaginary(imaginary))
        } else if !triangle_holds {
            Verdict::Atypical(Atypical::Triangle)
        } else if d2[0] <= d2[1] {
            Verdict::Nearer(names(0))
        } else {
            Verdict::Nearer(names(1))
        };
        Readout { length2, direct_d2, axes_used, position, d2, d2_pair, triangle_holds, verdict }
    }
}

/// The links a sample would have as one more concept firing at every
/// position of the sample: the tent kernel, `learning_rate · (1 − g/R)` for
/// each of its events `g < R` from one of its positions (gap 0: full rate).
/// Read, not learned. Length `m.n()`; only sensor tokens get links.
pub fn sample_links(m: &Manifold, events: &[Event]) -> Vec<f64> {
    let cfg = &m.config;
    let r = cfg.link_radius.max(1) as f64;
    let mut at: Vec<Event> = events.to_vec();
    at.sort_unstable_by_key(|e| (e.pos, e.slot));
    at.dedup_by_key(|e| (e.pos, e.slot));
    let mut w = vec![0.0; m.n()];
    for p in &at {
        for e in events.iter().filter(|e| (e.token as usize) < m.tokens) {
            let k = 1.0 - p.gap(e) / r;
            if k > 0.0 {
                w[e.token as usize] += cfg.learning_rate * k;
            }
        }
    }
    w
}

/// Gower's out-of-sample placement from signed squared distances `delta2`
/// to every concept of `m` (see the module notes): `x_k = Σ_j b_j c_jk / λ_k`,
/// `b_j = −½ (δ²_j − r_j)`, signed `λ_k`; 0 on axes with
/// `|λ_k| ≤ eigen_tolerance × max |λ|`.
pub fn gower(m: &Manifold, delta2: &[f64]) -> Vec<f64> {
    let n = m.n();
    let pts = &m.points;
    // Row means of the map's d², cached at training (recomputed only for a
    // manifold deserialised without them).
    let computed;
    let means: &[f64] = if m.d2_row_means.len() == n {
        &m.d2_row_means
    } else {
        computed = crate::manifold::row_means(&m.d2, n);
        &computed
    };
    let b: Vec<f64> = (0..n).map(|j| -0.5 * (delta2[j] - means[j])).collect();
    let ev = &m.space.eigenvalues;
    let lam_max = ev.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    let floor = m.config.eigen_tolerance * lam_max;
    // Real axis a has eigenvalue ev[a] (descending); imaginary axis a has
    // ev[len − 1 − a] (most negative first).
    let lambda = |k: usize| if k < pts.real_dims { ev[k] } else { ev[ev.len() - 1 - (k - pts.real_dims)] };
    (0..pts.dims())
        .map(|k| {
            let l = lambda(k);
            if l.abs() <= floor {
                0.0
            } else {
                (0..n).map(|j| b[j] * pts.row(j)[k]).sum::<f64>() / l
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::manifold::Sample;
    use crate::sensor::Token;

    fn line(tokens: &[Token]) -> Vec<Event> {
        tokens.iter().enumerate().map(|(p, &t)| Event { token: t, pos: [p as i32, 0, 0], slot: p as u32 + 1 }).collect()
    }

    #[test]
    fn the_readout_is_raw_and_reports_both_distances() {
        let mut samples: Vec<Sample> = (0..8).map(|_| Sample { events: line(&[0, 1, 2, 3]), label: None }).collect();
        for _ in 0..3 {
            samples.push(Sample { events: line(&[0, 1, 2, 3]), label: Some(0) });
            samples.push(Sample { events: line(&[0, 4, 5, 3]), label: Some(1) });
        }
        let m = Manifold::train(Config::default(), 8, &["A", "B"], &samples).unwrap();
        let pair = CriterionPair::named(&m, "A", "B").unwrap();
        let r = pair.read(&m, &line(&[0, 1, 2, 3]));
        assert!(r.d2.iter().all(|x| x.is_finite()) && r.d2_pair > 0.0);
        assert!(r.length2 > 0.0 && r.axes_used > 0);
        assert_eq!(r.position.len(), m.points.dims());
        // The verdict follows the stated rules exactly.
        match &r.verdict {
            Verdict::Atypical(Atypical::Imaginary(v)) => assert!(!v.is_empty() && r.d2.iter().any(|&x| x < 0.0)),
            Verdict::Atypical(Atypical::Triangle) => assert!(!r.triangle_holds),
            Verdict::Nearer(name) => assert_eq!(name == "A", r.d2[0] <= r.d2[1]),
        }
    }

    #[test]
    fn gower_puts_a_concept_back_on_its_own_coordinates() {
        let mut samples: Vec<Sample> = (0..8).map(|_| Sample { events: line(&[0, 1, 2, 3]), label: None }).collect();
        samples.push(Sample { events: line(&[0, 4, 5, 3, 1]), label: Some(1) });
        samples.push(Sample { events: line(&[2, 1, 0]), label: Some(0) });
        let m = Manifold::train(Config::default(), 8, &["A", "B"], &samples).unwrap();
        let n = m.n();
        for j in 0..n {
            let x = gower(&m, &m.d2[j * n..(j + 1) * n]);
            let scale = m.d2.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
            for i in 0..n {
                assert!((m.points.dist2_to(i, &x) - m.d2[i * n + j]).abs() <= 1e-8 * scale, "concept {j} vs {i}");
            }
        }
    }
}
