//! The phase channel: order as Hebbian phase.
//!
//! Written for words in sentences; here the "sentence" is any sample a
//! sensor scans (a beat window, an image raster), its "words" are the events
//! in each scan slot, and several events may share a slot. The math is
//! unchanged.
//!
//! Inside each sentence every word gets its slot number: a virtual START at
//! slot 0, the first word at 1, the second at 2, and so on, with the
//! sentence end (`END`) in the slot after the last word. Two words that fire
//! in the same sentence, `A` at slot `p` and `B` at slot `q > p` with
//! `q − p ≤ reach`, wire together with a *phase*: the link `A → B` adds, for
//! every color `m`,
//!
//! ```text
//! Z_m[A][B] += e^(i·θ_m(q − p)),        θ_m(g) = π·m·g / reach
//! ```
//!
//! so the link remembers how far apart the two words were, not just that
//! they met. Filling slot `k + 1` (the next slot is the slot count plus one),
//! every word already said, at slot `p`, votes for each word it is linked
//! to, its link turned back by the gap that word would now have:
//!
//! ```text
//! score(B) = Σ_p Σ_m Re( Z_m[A_p][B] · e^(−i·θ_m(k + 1 − p)) )
//! ```
//!
//! Links learned at exactly that gap add up in phase (resonance); the rest
//! cancel. Votes that agree also bind: every pair of words backing the same
//! word adds the product of their votes (`Σ_{k<l} v_k·v_l`), so a phrase
//! outweighs one loud word; nothing is divided. With `colors = reach` the colors tell every gap apart (the sum
//! over colors is `reach` for the right gap, at most 1 for a wrong one);
//! fewer colors blur neighbouring gaps.
//!
//! Learning is Hebbian (co-firing adds to a link; nothing is fitted or
//! back-propagated), and no score is divided by anything. The phase is its
//! own type: it is never stored in, or combined with, the geometric
//! imaginary axes of the Galileo space (SPEC.md §5).

use crate::sensor::{Event, Token};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// The `(gap, color) → (cos θ, sin θ)` table, built once on first use. A
/// cache of [`Phase::theta`], not learned state: it is never serialised and
/// never compared.
#[derive(Clone, Debug, Default)]
struct Turns(std::sync::OnceLock<Vec<(f64, f64)>>);

impl PartialEq for Turns {
    fn eq(&self, _: &Turns) -> bool {
        true
    }
}

/// Phase-coded order links between tokens, stored sparsely: for each
/// source token, its targets with one complex value per color.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Phase {
    /// Farthest gap (in slots) a link spans.
    pub reach: u32,
    /// Phase frequencies per link.
    pub colors: u32,
    /// `start[a]..start[a + 1]`: the links of source token `a`.
    pub start: Vec<u32>,
    /// Target token of each link.
    pub target: Vec<u32>,
    /// Per link, `colors` pairs `(re, im)`.
    pub z: Vec<f32>,
    /// Rotation table for scoring (built from `reach` and `colors` on first use).
    #[serde(skip)]
    turns: Turns,
}

impl Phase {
    /// The angle of gap `g` for color `m`.
    fn theta(&self, m: u32, g: u32) -> f64 {
        std::f64::consts::PI * m as f64 * g as f64 / self.reach.max(1) as f64
    }

    /// `(cos θ_m(g), sin θ_m(g))` at index `g · colors + m`, for every gap
    /// `0..=reach` and color: the same `f64` values [`Phase::theta`] gives,
    /// computed once instead of per vote.
    fn turns(&self) -> &[(f64, f64)] {
        self.turns.0.get_or_init(|| {
            (0..=self.reach)
                .flat_map(|g| (0..self.colors).map(move |m| (self.theta(m, g).cos(), self.theta(m, g).sin())))
                .collect()
        })
    }

    /// Learn from samples given as `(slot, token)` lists (any order). Every
    /// pair `A` at slot `p`, `B` at slot `q` with `1 ≤ q − p ≤ reach` adds
    /// `e^(i·θ_m(q − p))` to `A → B` for every color. `tokens` is the number
    /// of tokens; tokens `>= tokens` are never wired.
    pub fn learn_slots<'a>(samples: impl IntoIterator<Item = &'a [(u32, Token)]>, tokens: usize, reach: u32, colors: u32) -> Phase {
        let mut p = Phase { reach: reach.max(1), colors: colors.max(1), ..Phase::default() };
        let c = p.colors as usize;
        // Rotation of every gap 0..=reach, per color.
        let turn: Vec<Vec<(f32, f32)>> = (0..=p.reach)
            .map(|g| (0..p.colors).map(|m| (p.theta(m, g).cos() as f32, p.theta(m, g).sin() as f32)).collect())
            .collect();
        let mut index: FxHashMap<u64, usize> = FxHashMap::default();
        let mut sums: Vec<f32> = Vec::new();
        let mut sorted: Vec<(u32, Token)> = Vec::new();
        for sample in samples {
            sorted.clear();
            sorted.extend(sample.iter().copied().filter(|&(_, t)| (t as usize) < tokens));
            sorted.sort_by_key(|&(slot, _)| slot);
            for q in 0..sorted.len() {
                let (sq, b) = sorted[q];
                for &(sp, a) in sorted[..q].iter().rev() {
                    let gap = sq - sp;
                    if gap == 0 {
                        continue;
                    }
                    if gap > p.reach {
                        break;
                    }
                    let key = (a as u64) << 32 | b as u64;
                    let k = *index.entry(key).or_insert_with(|| {
                        sums.extend(std::iter::repeat(0.0).take(2 * c));
                        sums.len() / (2 * c) - 1
                    });
                    for (m, &(cos, sin)) in turn[gap as usize].iter().enumerate() {
                        sums[k * 2 * c + 2 * m] += cos;
                        sums[k * 2 * c + 2 * m + 1] += sin;
                    }
                }
            }
        }
        let mut keys: Vec<(u64, usize)> = index.into_iter().collect();
        keys.sort_unstable();
        p.start = vec![0; tokens + 1];
        for &(key, _) in &keys {
            p.start[(key >> 32) as usize + 1] += 1;
        }
        for a in 0..tokens {
            p.start[a + 1] += p.start[a];
        }
        p.target = keys.iter().map(|&(key, _)| key as u32).collect();
        p.z = keys.iter().flat_map(|&(_, k)| sums[k * 2 * c..(k + 1) * 2 * c].iter().copied()).collect();
        p
    }

    /// Learn from sensor events: each sample is one "sentence" with `start`
    /// (the START anchor) in slot 0 and its events in their scan slots.
    pub fn learn_events<'a>(samples: impl IntoIterator<Item = &'a [Event]>, tokens: usize, start: Token, reach: u32, colors: u32) -> Phase {
        let lists: Vec<Vec<(u32, Token)>> = samples
            .into_iter()
            .map(|events| std::iter::once((0, start)).chain(events.iter().map(|e| (e.slot, e.token))).collect())
            .collect();
        Phase::learn_slots(lists.iter().map(Vec::as_slice), tokens, reach, colors)
    }

    /// Learn from token chains (sentences separated by `end`), the language
    /// model's form: slot 0 of every sentence is START, written as `end`;
    /// `skip` (words outside the vocabulary) is never wired.
    pub fn learn(chains: &[Vec<Token>], tokens: usize, end: Token, skip: Token, reach: u32, colors: u32) -> Phase {
        let mut lists: Vec<Vec<(u32, Token)>> = Vec::new();
        for chain in chains {
            let mut sentence = vec![(0, end)];
            for &t in chain {
                let slot = sentence.len() as u32;
                sentence.push((slot, t));
                if t == end {
                    lists.push(std::mem::replace(&mut sentence, vec![(0, end)]));
                }
            }
            if sentence.len() > 1 {
                let slot = sentence.len() as u32;
                sentence.push((slot, end));
                lists.push(sentence);
            }
        }
        // Drop skipped words but keep their slots (they still count as distance).
        for l in &mut lists {
            l.retain(|&(_, t)| t != skip);
        }
        Phase::learn_slots(lists.iter().map(Vec::as_slice), tokens, reach, colors)
    }

    /// Is nothing learned?
    pub fn is_empty(&self) -> bool {
        self.target.is_empty()
    }

    /// Bytes the links take in memory.
    pub fn bytes(&self) -> usize {
        4 * (self.start.len() + self.target.len() + self.z.len())
    }

    /// The score of every token (`out`, one entry per token) to fill slot
    /// `next`, given what fired before it as `(slot, token)` (START included,
    /// at slot 0). Each event `g = next − slot` slots back (`1 ≤ g ≤ reach`)
    /// votes `v` with weight `fade^(g − 1)`, and votes that agree bind: the
    /// score is `Σ v_k + Σ_{k<l} v_k·v_l`. Nothing is divided.
    pub fn scores_at(&self, history: &[(u32, Token)], next: u32, fade: f64, out: &mut [f64]) {
        let (mut sum, mut sq) = (Vec::new(), Vec::new());
        self.scores_at_with_scratch(history, next, fade, out, &mut sum, &mut sq);
    }

    /// [`Phase::scores_at`] with caller-owned scratch buffers for the vote
    /// sums and squared votes (resized to `out.len()` as needed), so a slot
    /// loop allocates nothing. Same arithmetic, in the same order.
    pub fn scores_at_with_scratch(
        &self,
        history: &[(u32, Token)],
        next: u32,
        fade: f64,
        out: &mut [f64],
        sum: &mut Vec<f64>,
        sq: &mut Vec<f64>,
    ) {
        out.iter_mut().for_each(|x| *x = 0.0);
        if self.is_empty() {
            return;
        }
        let c = self.colors as usize;
        sum.clear();
        sum.resize(out.len(), 0.0);
        sq.clear();
        sq.resize(out.len(), 0.0);
        let turns = self.turns();
        for &(slot, a) in history {
            let a = a as usize;
            if slot >= next || next - slot > self.reach || a + 1 >= self.start.len() {
                continue;
            }
            let gap = next - slot;
            let weight = fade.powi(gap as i32 - 1);
            let back = &turns[gap as usize * c..(gap as usize + 1) * c];
            for k in self.start[a] as usize..self.start[a + 1] as usize {
                let z = &self.z[k * 2 * c..(k + 1) * 2 * c];
                // Re(z · e^(−iθ)) = re·cos θ + im·sin θ.
                let vote: f64 = back.iter().enumerate().map(|(m, &(cos, sin))| z[2 * m] as f64 * cos + z[2 * m + 1] as f64 * sin).sum();
                let t = self.target[k] as usize;
                if t < out.len() {
                    let v = weight * vote;
                    sum[t] += v;
                    sq[t] += v * v;
                }
            }
        }
        // Each vote, plus every pair of votes that agree: Σ v_k + Σ_{k<l} v_k v_l,
        // where Σ_{k<l} v_k v_l = ((Σ v)² − Σ v²) / 2. A token voted for once
        // adds nothing to the second term; two events backing the same token
        // at the right gaps multiply. Nothing is divided by anything.
        for t in 0..out.len() {
            out[t] = sum[t] + (sum[t] * sum[t] - sq[t]) / 2.0;
        }
    }

    /// The language model's form of [`Phase::scores_at`]: the current
    /// sentence starts after the last `end` in `history`, START in slot 0,
    /// and the next slot is its length.
    pub fn scores(&self, history: &[Token], end: Token, fade: f64, out: &mut [f64]) {
        let from = history.iter().rposition(|&t| t == end).map_or(0, |i| i + 1);
        let sentence: Vec<(u32, Token)> =
            std::iter::once(end).chain(history[from..].iter().copied()).enumerate().map(|(s, t)| (s as u32, t)).collect();
        self.scores_at(&sentence, sentence.len() as u32, fade, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: Token = 9;
    const SKIP: Token = 10;

    fn best(p: &Phase, history: &[Token]) -> Token {
        let mut s = vec![0.0; 11];
        p.scores(history, END, 1.0, &mut s);
        (0..11).fold(0, |b, t| if s[t] > s[b] { t } else { b }) as Token
    }

    #[test]
    fn the_slot_after_the_last_says_the_next_word() {
        // "the pig was very fat" and "the cow was not fat": after "the pig
        // was very", slot 5 is "fat"; after "the", slot 2 is pig or cow.
        let (the, pig, was, very, fat, cow, not) = (0, 1, 2, 3, 4, 5, 6);
        let chains = vec![vec![the, pig, was, very, fat, END, the, cow, was, not, fat, END]];
        let p = Phase::learn(&chains, 11, END, SKIP, 8, 8);
        assert_eq!(best(&p, &[END, the, pig, was, very]), fat);
        assert_eq!(best(&p, &[END, the, pig, was]), very, "pig was → very, not not");
        assert_eq!(best(&p, &[END, the, cow, was]), not, "cow was → not");
        assert_eq!(best(&p, &[END, the, pig, was, very, fat]), END);
        assert_eq!(best(&p, &[END]), the, "START → the");
    }

    #[test]
    fn a_learned_gap_resonates_and_other_gaps_cancel() {
        // a is followed by b three slots later, always.
        let chains = vec![vec![0, 1, 2, 3, END]; 20];
        let p = Phase::learn(&chains, 11, END, SKIP, 8, 8);
        let mut s = vec![0.0; 11];
        // a at slot 1; after two more words the next slot is 4: gap 3, as learned.
        p.scores(&[END, 0, 1, 2], END, 1.0, &mut s);
        let right = s[3];
        p.scores(&[END, 0, 1], END, 1.0, &mut s);
        assert!(right > 4.0 * s[3].abs(), "gap 3 {right} vs gap 2 {}", s[3]);
    }

    #[test]
    fn words_outside_the_vocabulary_are_never_wired() {
        let p = Phase::learn(&[vec![0, SKIP, 1, END]], 11, END, SKIP, 8, 8);
        assert!(!p.target.contains(&SKIP));
        assert!(p.start[SKIP as usize] == p.start[SKIP as usize + 1]);
        assert_eq!(p.z.len(), p.target.len() * 16);
    }

    #[test]
    fn several_events_per_slot_vote_together() {
        // Slot 1 holds {0, 1}, slot 2 holds {2}; always. Both 0 and 1 back 2
        // at gap 1, so the agreeing pair adds v₀·v₁ on top of v₀ + v₁.
        let ev = |token, slot| Event { token, pos: [slot as i32, 0, 0], slot };
        let sample = vec![ev(0, 1), ev(1, 1), ev(2, 2)];
        let p = Phase::learn_events(vec![sample.as_slice(); 5], 11, END, 8, 8);
        let mut s = vec![0.0; 11];
        p.scores_at(&[(0, END), (1, 0), (1, 1)], 2, 1.0, &mut s);
        // START (gap 2), 0 and 1 (gap 1) each vote 5 sightings × 8 colors in
        // phase = 40: Σ v = 120, plus three agreeing pairs of 40·40.
        let right = s[2];
        assert!((right - (120.0 + 3.0 * 1600.0)).abs() < 1e-3, "{right}");
        // One slot late every gap is wrong by one: Σ_m cos(πm/8) = 1, so each
        // vote is 5 and the score 15 + 3·25 = 90.
        p.scores_at(&[(0, END), (1, 0), (1, 1)], 3, 1.0, &mut s);
        assert!((s[2] - 90.0).abs() < 1e-3, "{}", s[2]);
    }
}
