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
| `galileo-ecg` | Haar `Wavelet1DSensor` (encode/decode), synthetic ECG with injected PVC / missed beat / ST elevation / novel artifact, MIT-BIH WFDB loader (checksum-verified), N = 1 evaluation on synthetic and real records |

```sh
cargo test --release                                       # 42 tests; 2 open targets ignored
cargo test --release -- --ignored                          # the open targets (currently failing)
cargo run --release -p galileo-ecg --example n1_report     # the two-stage readout
cargo run --release -p galileo-ecg --example mitdb_report -- 100 119   # real records (see below)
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

## Real MIT-BIH records 100 and 119 (MLII)

Download `100` and `119` (`.hea`, `.dat`, `.atr`) from https://physionet.org/files/mitdb/1.0.0/
into `data/mitdb/` (gitignored). The loader converts samples to millivolts with the header's gain
(200 per mV) and baseline (ADC zero 1024). It checks every channel against the header's first
value and 16-bit checksum. The beat counts match PhysioNet: record 100 has 2239 N, 33 A and 1 V;
record 119 has 1543 N and 444 V.

Pipeline: one pass on the record's first 200 `N` beats, unlabelled. Every later beat is read by the
phase verdict. Windows are 256 samples at 250 Hz, R at sample 100, raw millivolts: no filtering, no
baseline removal, no scaling. Positive = any non-`N` beat.

| Record | Baseline | N flagged (1 − specificity) | V flagged | A flagged | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| 100 | 200 N (2.7 min) | 552/2037 | 1/1 | 18/32 | 57.6% | 72.9% |
| 119 | 200 N (4.0 min) | 176/1342 | 385/385 | — | 100% | 86.9% |
| 100 | 400 N | 202/1837 | 1/1 | 16/29 | 56.7% | 89.0% |
| 119 | 400 N | 86/1142 | 323/323 | — | 100% | 92.5% |
| 100 | 800 N | 61/1437 | 1/1 | 12/27 | 46.4% | 95.8% |
| 119 | 800 N | 48/742 | 244/244 | — | 100% | 93.5% |

(A longer baseline leaves fewer beats to test, so the rows are not on identical beats.)

What does not carry over from the synthetic data:
- **Baseline wander is the main source of false alarms.** The `a4` band codes the absolute level,
  so a level the baseline never had makes new tokens. On 119, 42% of the false alarms are beats
  whose level lies outside the range of the 200 training beats, against 1.7% of correctly passed
  beats. On 100 the figures are 12% vs 1%.
- **Heart-rate changes** account for 26% of the false alarms on 100 (5% of passed beats). Those
  beats' spacing to the neighbouring beats falls outside what the baseline saw. On 100 the false
  alarms cluster about 100 ms before R (the P wave), which is also where an A beat differs. That
  is why A beats are caught only 44–56% of the time.
- **Quantization:** 100 fits: nothing is clamped, the largest |bin| is 5 and decode error is
  0.26 mV. 119 does not fit: its level is −0.95 mV and its R wave 2.15 mV, so 0.9% of `a4` and
  0.25% of `d4` coefficients clamp at ±10 and decode error reaches 0.72 mV.
- **200 beats is 3–4 minutes.** Its ceilings do not cover the rest of a 30-minute strip, and
  specificity falls in the last quarter.

## Sensor calibration (Oscar, December 2026)

Three changes, made after the uncalibrated run above (commit 3333f94):
- `a4` makes no tokens. It is the band below about 8 Hz, so it carries the level and DC offset, and
  also the P and T waves and the ST segment.
- Bins run ±20 (was ±10), with the same steps in mV.
- The MIT-BIH baseline is the first 400 `N` beats (`mitdb::BASELINE`).

Each change measured separately, all with a 400-beat baseline:

| Setting | 100 specificity | 100 A flagged | 100 sensitivity | 119 specificity | 119 V flagged | Decode error 100 / 119 (mV) |
|---|---|---|---|---|---|---|
| uncalibrated (200 N) | 72.9% | 18/32 | 57.6% | 86.9% | 385/385 | 0.26 / 0.72 |
| 400 N only | 89.0% | 16/29 | 56.7% | 92.5% | 323/323 | 0.28 / 0.76 |
| + bins ±20 | 89.0% | 16/29 | 56.7% | 92.5% | 323/323 | 0.28 / 0.28 |
| **+ a4 dropped (default)** | **94.5%** | **13/29** | **46.7%** | **96.2%** | **323/323** | 0.23 / 0.24 (tokenized bands); 0.70 / 2.01 (raw) |

- Bins ±20 end the clamping on 119 (it had 66 `a4` and 30 `d4` coefficients clamped) but change no
  verdict.
- Dropping `a4` gives the whole specificity gain and costs A beats. With `a4` gone, `decode` rebuilds
  the bands the tokens carry and no longer the raw window.
- On the synthetic suite it costs ST elevation (patient 7: 25/30) and missed beats (patients 3, 42
  and 1000 now 0/30). Both are open, ignored targets on every patient.
- **Not adopted, probed for comparison:** keeping `a4` and removing only the window's own mean (the
  single DC coefficient of a full-depth Haar transform) gave specificity 89.9% on 100 and 94.4% on
  119, with A flagged 22/29 (76%) and V 323/323.

Records 208 and 213 contain fusion beats for later out-of-distribution tests: 208 has 1586 N, 992 V,
373 F, 2 S and 2 Q; 213 has 2641 N, 220 V, 362 F, 25 A and 3 a.

## Status of the pieces

- Wavelet sensor: deterministic, exactly invertible Haar transform. Fixed quantization steps of 0.5,
  0.4, 0.3, 0.25 and 0.25 mV for a4, d4, d3, d2 and d1, and bins of ±20. `a4` makes no tokens.
  Synthetic normal beats' tokenized bands reconstruct within 0.22 mV.
  Finer steps let ordinary noise drop as deeply as any anomaly.
- WFDB loader: header, format-212 and MIT `.atr` parsing are unit-tested on hand-built bytes and
  verified on the real records 100 and 119 (first value, checksum, PhysioNet's beat counts).
- Fixed while forking: Huey's `lengths` used to return silent zeros when faer did not converge. With
  737 never-fired tokens this collapsed the ruler to 0 for some patients. Lengths are now computed
  on the linked block, which is exact, and a failure is reported as an error. **The same silent
  fallback is still in Delacroix's `space.rs`.**
