//! Fire together, wire together.
//!
//! Every pair of *different* tokens that fire within `link_radius` (R) grid
//! units of each other strengthens its symmetric link by a sharp local
//! kernel, the tent:
//!
//! ```text
//! W_ij += learning_rate · max(0, 1 − |t_i − t_j| / R)
//! ```
//!
//! Neighbours get the strongest update, words two apart less, and past `R`
//! nothing at all: no tail bleeds across clauses (unlike an exponential
//! fade) and no word at the edge counts as much as a neighbour (unlike
//! CATPAC's flat box). Positions of words cut by the vocabulary cap still
//! count as distance.
//!
//! There are no self-links: a neuron is never wired to itself, so the
//! diagonal of `W` is zero. The map computes each concept's diagonal from
//! the links afterwards (Huey's rule, [`crate::space`]), which is what lets
//! the space be non-Euclidean. Nothing taken from the data rescales the links.
//!
//! [`train_links`] is the rule on a stream (one token per position, as in the
//! language model); [`train_events`] is the same rule on sensor events, where
//! several tokens may fire at one position (gap 0, full weight) and positions
//! may be 1D, 2D or 3D. Order is learned separately by the phase channel
//! ([`crate::phase`]).

use crate::config::Config;
use crate::mat::Mat32;
use crate::sensor::Event;

/// Learn the symmetric links `W` (zero diagonal) from training streams, in
/// full precision, row-major. Streams hold neuron ids; `-1` marks a word cut
/// by the vocabulary cap.
pub fn train_links(streams: &[Vec<i32>], n: usize, config: &Config) -> Vec<f64> {
    let r = config.link_radius.max(1);
    let kernel: Vec<f64> = (0..r).map(|g| config.learning_rate * (1.0 - g as f64 / r as f64)).collect();
    // Upper triangle only; mirrored at the end.
    let mut w = vec![0.0f64; n * n];
    for stream in streams {
        for (t, &i) in stream.iter().enumerate() {
            if i < 0 {
                continue;
            }
            for (g, &k) in kernel.iter().enumerate().skip(1) {
                match stream.get(t + g) {
                    Some(&j) if j >= 0 && j != i => {
                        let (lo, hi) = (i.min(j) as usize, i.max(j) as usize);
                        w[lo * n + hi] += k;
                    }
                    Some(_) => {}
                    None => break,
                }
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            w[j * n + i] = w[i * n + j];
        }
    }
    w
}

/// [`train_links`] as an `f32` matrix.
pub fn train_associations(streams: &[Vec<i32>], n: usize, config: &Config) -> Mat32 {
    let w = train_links(streams, n, config);
    Mat32::from_vec(n, w.into_iter().map(|x| x as f32).collect()).expect("n × n")
}

/// Learn the symmetric links `W` (zero diagonal, `n × n`, row-major) from
/// samples of sensor events in one pass: every pair of events with different
/// tokens and grid distance `g < R` adds `learning_rate · (1 − g/R)`. Events
/// at the same position (`g = 0`) wire with the full rate. Nothing taken from
/// the data rescales the links. Tokens `>= n` are ignored.
pub fn train_events<'a>(samples: impl IntoIterator<Item = &'a [Event]>, n: usize, config: &Config) -> Vec<f64> {
    let r = config.link_radius.max(1) as f64;
    let mut w = vec![0.0f64; n * n];
    for events in samples {
        for (a, e) in events.iter().enumerate() {
            if e.token as usize >= n {
                continue;
            }
            for f in &events[a + 1..] {
                if f.token == e.token || f.token as usize >= n {
                    continue;
                }
                let k = 1.0 - e.gap(f) / r;
                if k > 0.0 {
                    let (lo, hi) = (e.token.min(f.token) as usize, e.token.max(f.token) as usize);
                    w[lo * n + hi] += config.learning_rate * k;
                }
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            w[j * n + i] = w[i * n + j];
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The rule exactly as written, over every pair of positions.
    fn naive(streams: &[Vec<i32>], n: usize, c: &Config) -> Vec<f64> {
        let mut w = vec![0.0f64; n * n];
        let r = c.link_radius as f64;
        for s in streams {
            for a in 0..s.len() {
                for b in 0..s.len() {
                    let k = (1.0 - (a as f64 - b as f64).abs() / r).max(0.0);
                    if s[a] >= 0 && s[b] >= 0 && s[a] != s[b] && a < b {
                        w[s[a] as usize * n + s[b] as usize] += c.learning_rate * k;
                        w[s[b] as usize * n + s[a] as usize] += c.learning_rate * k;
                    }
                }
            }
        }
        w
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn fast_equals_naive(s in prop::collection::vec(prop::collection::vec(-1i32..9, 0..60), 1..4), radius in 1usize..9) {
            let c = Config { link_radius: radius, ..Config::default() };
            let fast = train_links(&s, 9, &c);
            let slow = naive(&s, 9, &c);
            for k in 0..81 {
                prop_assert!((fast[k] - slow[k]).abs() < 1e-9 * (1.0 + slow[k].abs()), "{k}: {} {}", fast[k], slow[k]);
            }
        }
    }

    #[test]
    fn the_tent_kernel_has_finite_support() {
        // Radius 4: gap 1 gets 3/4, gap 3 gets 1/4, gap 4 and beyond nothing.
        let c = Config { link_radius: 4, learning_rate: 1.0, ..Config::default() };
        let w = train_associations(&[vec![0, 1, -1, 2, 3, -1, -1, 4]], 5, &c);
        assert!(w.zero_diagonal() && w.is_symmetric());
        assert_eq!((w.get(0, 1), w.get(0, 2), w.get(0, 3), w.get(0, 4)), (0.75, 0.25, 0.0, 0.0));
        assert_eq!(w.get(2, 3), 0.75);
    }

    #[test]
    fn events_on_a_line_match_the_stream_rule() {
        // The same tokens as a stream, and as events one per position.
        let c = Config { link_radius: 4, learning_rate: 1.0, ..Config::default() };
        let stream = vec![0, 1, -1, 2, 3, -1, -1, 4];
        let events: Vec<Event> = stream
            .iter()
            .enumerate()
            .filter(|(_, &t)| t >= 0)
            .map(|(p, &t)| Event { token: t as u32, pos: [p as i32, 0, 0], slot: p as u32 + 1 })
            .collect();
        assert_eq!(train_events([events.as_slice()], 5, &c), train_links(&[stream], 5, &c));
    }

    #[test]
    fn same_position_wires_fully_and_never_to_itself() {
        let c = Config { link_radius: 3, learning_rate: 1.0, ..Config::default() };
        let at = |token, p| Event { token, pos: [p, 0, 0], slot: p as u32 + 1 };
        let w = train_events([[at(0, 0), at(1, 0), at(1, 0), at(2, 3)].as_slice()], 3, &c);
        assert_eq!(w[1], 2.0, "two co-located firings of 1 with 0");
        assert_eq!(w[2], 0.0, "gap 3 = R: nothing");
        assert!((0..3).all(|i| w[i * 3 + i] == 0.0));
    }
}
