# galileo-signal

The Delacroix non-Euclidean Hebbian core, without the text, applied to physiological waveforms.
Raw data enters only through a `Sensor`, so the same manifold can take 1D signals (ECG, first), 2D
patches (X-ray) or 3D voxels (CT/MRI).

Forked from [Delacroix](https://github.com/NathansDomainSolutions/Delacroix) `claude/review-fixes`
(551bf3b) with history. Mathematical conventions: [CLAUDE.md](CLAUDE.md) (§13 for this fork).

## Layout

| Crate | What |
|---|---|
| `galileo-core` | `Sensor` / `Event` interface, tent-kernel Hebbian links (R = 3, single pass), Huey diagonal + triangle rule + full-signature Torgerson space, phase channel (`START`, agreeing pairs), spreading activation (0.005 cut-off), `Manifold`, `CriterionPair` (Gower placement) |
| `galileo-ecg` | Haar `Wavelet1DSensor` (encode/decode), synthetic ECG with injected PVC / missed beat / ST elevation / novel artifact, MIT-BIH WFDB loader stub, N = 1 evaluation |

```sh
cargo test --release                                       # 39 tests; 1 open target ignored
cargo test --release -- --ignored                          # the open target (currently failing)
cargo run --release -p galileo-ecg --example n1_report     # the two-stage readout
```

## Two-stage readout

1. **Primary: the phase channel decides and localises.** Per slot, the destructive drop (best
   rival's score − the actual token's score) is compared with the most the patient's own baseline
   ever reached in that slot. A beat with any slot past that ceiling is `ANOMALY`; one with none is
   `NORMAL_SINUS`. `decode()` of the events in those slots projects the finding back onto the
   waveform as a heatmap.
2. **Secondary: criterion-pair geometry, as a diagnostic.** The beat is placed in the map by Gower's
   out-of-sample rule (`galileo_core::criterion`), and the readout reports its raw signed d² to both
   anchors and the geometric verdict (nearer anchor, or ATYPICAL). This readout is not used for
   the verdict; see the open question below for why.

## N = 1 result (patient 1, seed 2, 30 held-out beats per kind)

Training: 200 unlabelled normal beats, plus 15 `NORMAL_SINUS` and 15 `ANOMALY` references
(5 PVC, 5 missed, 5 ST). The novel artifact is never shown. Both anchors fire at every position of
their references.

Map: 842 concepts, 458 real and 384 imaginary axes, warp 1.0344, round trip 5.3e-15 on every axis.
Only 98 concepts have any links. The other 744 tokens never fired and sit at one point, so 744 of
the eigenvalues are rounding noise of zero (|λ| ≤ 1e-12 · max |λ|). Gower divides only by the 98
above `eigen_tolerance` (90 positive, 8 negative). Ruler d²(NORMAL_SINUS, ANOMALY) = 331.6.

| Kind | Phase verdict | Deepest drop in true region | Geometry (diagnostic) | d² < 0 |
|---|---|---|---|---|
| normal | NORMAL_SINUS 30/30 | — | NORMAL_SINUS 30 | 0 |
| PVC | ANOMALY 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |
| missed beat | ANOMALY 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |
| ST elevation | ANOMALY 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |
| novel artifact | ANOMALY 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |

Phase verdict on patients 3, 7, 42 and 1000 (all checked by the tests):
- Normal beats called `NORMAL_SINUS`: 28, 29, 29 and 28 of 30.
- PVC, ST elevation and the novel artifact called `ANOMALY`: 29 or 30 of 30 every time. The deepest
  drop lies in the true region in 29 or 30 of 30.
- Missed beats: 30, 30, 30 and **4** of 30. A flat, absent QRS sounds "too expected" to the phase
  channel for some patients. This is the open target `cargo test -- --ignored` shows.
- A missed beat's heatmap is empty: what is missing decodes to zero. The flagged slots still mark
  where the beat went missing.

## Open question: what the geometry can say

- **Pairwise distances can't be imaginary.** With Huey's diagonal, the triangle-rule d² between two
  concepts is always ≥ 0 (proof in `criterion.rs`).
- **Gower recovers the sample's own distances.** Gower places a beat so that its scalar product with
  each concept is `−½(δ²_j − r_j)`. Both anchors lie inside the span of the axes it uses, so
  `d²→NORMAL − d²→ANOMALY` reduces to `|c_N|² − |c_A|² − 2(b_N − b_A)`. A beat never fires
  together with an anchor, so its direct `δ²` to each anchor is `S_ss + S_aa`. The difference is
  therefore a constant of the map, and every beat gets the same geometric verdict. A test checks
  this.
- **Tried and not adopted (December 2026):**
  - Wiring `ANOMALY` only where references diverge from the baseline made the anchors' lengths
    unequal, and everything read `ANOMALY`.
  - A summed placement put every beat about 5e5 from both anchors, against a ruler of 332.
  - Linking a beat to an anchor through the tokens they share made direct d² negative for every
    beat, and everything read `NORMAL_SINUS`.
- To say anything, the geometry needs a link between a beat and the anchors, or a placement of only
  the phase-flagged tokens rather than the whole beat. Both need Oscar's decision.

## Status of the pieces

- Wavelet sensor: deterministic, exactly invertible Haar transform. Fixed quantization steps of 0.5,
  0.4, 0.3, 0.25 and 0.25 mV for a4, d4, d3, d2 and d1. Normal beats reconstruct within 0.26 mV.
  Finer steps let ordinary noise drop as deeply as any anomaly.
- WFDB loader: header, format-212 and MIT `.atr` parsing are unit-tested on hand-built bytes. It has
  **not** been run on the real MIT-BIH files yet.
- Fixed while forking: Huey's `lengths` used to return silent zeros when faer did not converge. With
  737 never-fired tokens this collapsed the ruler to 0 for some patients. Lengths are now computed
  on the linked block, which is exact, and a failure is reported as an error. **The same silent
  fallback is still in Delacroix's `space.rs`.**
