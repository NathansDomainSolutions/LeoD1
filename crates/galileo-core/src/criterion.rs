//! The Galileo criterion pair as a fixed geometric ruler.
//!
//! Two anchor concepts (`NORMAL_SINUS` / `ANOMALY` for ECG, `BENIGN` /
//! `MALIGNANT` for imaging) sit in the map like any other concept. A new
//! sample is read into the trained network: its tokens are clamped on,
//! activation spreads through the centred links (CATPAC's `cycle`, bounded
//! by the transfer function only), and every token concept above the
//! readout cut-off (`activation_threshold`, 0.005) takes part. The sample's
//! position is the activation-weighted **sum** of those concepts' vectors on
//! every axis, real and imaginary (nothing divided, so a sample that evokes
//! more lies farther out; the anchors are the ruler and are left out of the
//! sum).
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
//! Pairwise concept distances are therefore never imaginary; the space's
//! imaginary axes come from triangles those real distances break. And two
//! concepts that never co-fired (a test sample and an anchor) have
//! `d² = S_ii + S_jj`, which says nothing about the sample. So a sample has
//! to be *placed* among the concepts, and only a placed point can have
//! `d² < 0` to an anchor. How to place it is the open question noted in the
//! README; the summed placement here is the first candidate.

use crate::activation::{spread, SpreadParams};
use crate::manifold::Manifold;
use crate::sensor::{Event, Token};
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
    /// Token concepts above the cut-off, with their activation.
    pub evoked: Vec<(Token, f32)>,
    /// Activation each anchor reached (diagnostic; not used in the position).
    pub anchor_activation: [f32; 2],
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
        let mut inputs: Vec<u32> = events.iter().map(|e| e.token).filter(|&t| (t as usize) < m.tokens).collect();
        inputs.sort_unstable();
        inputs.dedup();
        let s = spread(&m.links, &inputs, &SpreadParams::from_config(cfg));
        let a = s.last();
        let evoked: Vec<(Token, f32)> =
            (0..m.tokens).filter(|&i| a[i] as f64 > cfg.activation_threshold).map(|i| (i as Token, a[i])).collect();
        let pts = &m.points;
        let mut position = vec![0.0; pts.dims()];
        for &(i, x) in &evoked {
            for (p, c) in position.iter_mut().zip(pts.row(i as usize)) {
                *p += x as f64 * c;
            }
        }
        let [ia, ib] = self.anchors.map(|k| m.anchor(k) as usize);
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
        Readout { evoked, anchor_activation: [a[ia], a[ib]], position, d2, d2_pair, triangle_holds, verdict }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::manifold::Sample;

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
        assert!(!r.evoked.is_empty());
        assert_eq!(r.position.len(), m.points.dims());
        // The verdict follows the stated rules exactly.
        match &r.verdict {
            Verdict::Atypical(Atypical::Imaginary(v)) => assert!(!v.is_empty() && r.d2.iter().any(|&x| x < 0.0)),
            Verdict::Atypical(Atypical::Triangle) => assert!(!r.triangle_holds),
            Verdict::Nearer(name) => assert_eq!(name == "A", r.d2[0] <= r.d2[1]),
        }
    }
}
