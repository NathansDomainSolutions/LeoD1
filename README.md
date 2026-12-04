# galileo-signal

The Delacroix non-Euclidean Hebbian core, without the text, applied to physiological waveforms.
Raw data enters only through a `Sensor`, so the same manifold can take 1D signals (ECG, first), 2D
patches (X-ray) or 3D voxels (CT/MRI).

Derived from [Delacroix](https://github.com/NathansDomainSolutions/Delacroix) (commit 551bf3b), with
history. The mathematical invariants are specified in [SPEC.md](SPEC.md).

## Layout

| Crate | What |
|---|---|
| `galileo-core` | `Sensor` / `Event` interface, tent-kernel Hebbian links (R = 3, single pass), Huey diagonal + triangle rule + full-signature Torgerson space, phase channel (`START`, agreeing pairs), spreading activation (0.005 cut-off), `Manifold`, `CriterionPair` (Gower placement) |
| `galileo-ecg` | Haar `Wavelet1DSensor` (encode/decode), synthetic ECG with injected PVC / missed beat / ST elevation / novel artifact, MIT-BIH WFDB loader (checksum-verified), N = 1 evaluation on synthetic and real records |
| `leo-app` | **Leo**, the N = 1 ECG workstation (desktop GUI, below) |

```sh
cargo test --release --workspace                           # 58 tests; 2 open targets ignored
cargo test --release -- --ignored                          # the open targets (currently failing)
cargo run --release -p galileo-ecg --example n1_report     # the two-stage readout
cargo run --release -p galileo-ecg --example mitdb_report -- 100 119   # real records (see below)
cargo run --release -p galileo-ecg --example benchmark     # reading options on 100, 119, 208, 213 + synthetic
cargo run --release -p leo-app --bin leo                   # the Leo workstation
```

## Leo: the N = 1 ECG workstation

`leo` opens `data/mitdb/119` if it is present, otherwise a synthetic N = 1 patient. Loading,
single-pass training and parallel evaluation run on a background thread, so the UI stays responsive.

- **Top bar:** open a WFDB record (`.hea`), run the synthetic patient, choose the lead, set the
  baseline beat count (default 400), settings.
- **Sidebar:** the record card (sampling rate, duration, lead, gain and baseline, checksum
  verification), sensitivity and specificity, specificity by quarter of the strip, a per-label
  breakdown, and a beat navigator filtered by all, flagged, or label.
- **ECG strip and beat inspector:** the raw trace on a clinical grid (0.04 s / 0.1 mV and
  0.2 s / 0.5 mV) with beat markers coloured by Leo's verdict and the annotation symbol. The
  selected beat's 256-sample window is overlaid with the inverse-wavelet `decode()` of its flagged
  slots, next to the per-slot destructive drop against the patient's ceiling.
- **Non-Euclidean manifold:** the patient's Galileo space in 3-D on any three real (`1, 2, …`) or
  imaginary (`i1, i2, …`) axes. Only linked tokens are shown, coloured by wavelet band; the selected
  beat's tokens are lit and its phase-flagged tokens are red. The geometry inspector shows the axis
  counts, warp, the round-trip check and the full eigenvalue spectrum.

Phase readout performance: `Phase` caches its rotation table, `phase_profile` reuses its buffers and
a flat per-group table, and MIT-BIH beats are read in parallel. Records 100, 119 and 213 evaluate in
1.1, 1.1 and 1.4 s (from 2.5, 2.6 and 5.0 s) with identical verdicts.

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
  the phase-flagged tokens rather than the whole beat. Both are open design decisions.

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

## Sensor calibration

Made after the uncalibrated run above (commit 3333f94):
- **The window's mean is removed before the transform.** This is exactly the single DC coefficient
  of a full-depth Haar transform, so a DC offset makes no new tokens. `a4` keeps its tokens: P, T
  and the ST segment stay.
- Bins run ±20 (was ±10), with the same steps in mV; since widened to ±24 so `a4` has headroom on
  213 (verdicts unchanged on 100, 119 and 213).
- The MIT-BIH baseline is the first 400 `N` beats (`mitdb::BASELINE`).

Each change measured separately, all with a 400-beat baseline unless noted:

| Setting | 100 specificity | 100 A flagged | 100 sensitivity | 119 specificity | 119 V flagged | Decode error 100 / 119 (mV), tokenized bands |
|---|---|---|---|---|---|---|
| uncalibrated (200 N) | 72.9% | 18/32 | 57.6% | 86.9% | 385/385 | 0.26 / 0.72 |
| 400 N only | 89.0% | 16/29 | 56.7% | 92.5% | 323/323 | 0.28 / 0.76 |
| + bins ±20 | 89.0% | 16/29 | 56.7% | 92.5% | 323/323 | 0.28 / 0.28 |
| `a4` dropped instead (commit a2bdce6, reverted) | 94.5% | 13/29 | 46.7% | 96.2% | 323/323 | 0.23 / 0.24 |
| **+ window mean removed (default)** | **89.9%** | **22/29** | **76.7%** | **94.4%** | **323/323** | 0.26 / 0.28 |

- Bins ±20 end the clamping on 119 (it had 66 `a4` and 30 `d4` coefficients clamped) but change no
  verdict. After mean removal, `a4` reaches |bin| 19 on 119 and 20 on 213 in the training beats,
  which is at the cap.
- Dropping all of `a4` gave the most specificity but cost A beats, ST elevation (synthetic patient
  7: 25/30) and missed beats (synthetic patients 3, 42 and 1000: 0/30). Removing only the mean keeps
  most of the specificity gain and catches A beats best.
- Synthetic suite with mean removal:
  - ST elevation detected 29–30/30 on every patient.
  - Its localisation is 25, 27, 29, 30 and 29 of 30 (patients 1, 3, 7, 42, 1000; open, ignored),
    because a raised ST segment shifts the window mean and every `a4` coefficient with it.
  - Missed beats: 30, 1, 0, 30 and 0 of 30 (open, ignored).

### Record 213 (N, V, F, A and a together; 400 N baseline, 4.7 min)

| Label | Beats | Flagged ANOMALY |
|---|---|---|
| N | 2238 | 531 (23.7%) |
| V | 198 | 197 (99.5%) |
| F | 272 | 197 (72.4%) |
| A | 24 | 23 (95.8%) |
| a | 3 | 3 (100%) |

Sensitivity is 84.5% (420/497) and specificity 76.3% (1707/2238). Specificity falls across the strip
by quarter: 91.1%, 77.5%, 73.4% and 63.1%. The patient's normal beats drift away from the first five
minutes. Fusion beats, half normal and half ventricular by definition, are the hardest anomaly.

Record 208 (1586 N, 992 V, 373 F, 2 S, 2 Q; checksum-verified): sensitivity 92.9%, specificity
91.3%, V 774/776, F 210/281.

## Reading options (400 N baseline)

`mitdb::Options` adds three refinements. Each is strictly causal and uses only order statistics and
fixed constants: nothing is divided by, or rescaled with, anything taken from the data. The
default is still the original reading (largest baseline drop, no RR token, no adaptation): every
option trades specificity for sensitivity on real records, so none is switched on by default.
`leo` exposes all three under Settings; `benchmark` and `mitdb_report` (`GALILEO_RANK`,
`GALILEO_RR=1`, `GALILEO_ADAPT=grow:200`) reproduce the numbers.

- **Rank-order ceiling (`rank = k`):** per slot, the k-th largest baseline drop instead of the
  largest.
- **RR-interval token (`rr`):** the interval since the previous annotated R peak, in fixed 40 ms
  bins over 200–2000 ms, fires in slot 1 as its own rival group.
- **Drift adaptation (`adapt`):** only beats Leo itself passed as `NORMAL_SINUS` (never the
  annotations) are used. `Grow` keeps the baseline and adds every passed beat; every 200 beats
  the phase channel is relearned from that set in one fresh Hebbian pass, with its in-sample
  ceiling. Each block of beats is read with a model built only from beats before it (tested).

| Record | Reading | Sens. | Spec. | V | A | F | Spec. Q1 / Q2 / Q3 / Q4 |
|---|---|---|---|---|---|---|---|
| 100 | original | 76.7 | 89.9 | 1/1 | 22/29 | — | 90.7 / 94.1 / 90.0 / 84.7 |
| 100 | rank 2 | 90.0 | 83.8 | 1/1 | 26/29 | — | 84.1 / 90.2 / 83.3 / 77.5 |
| 100 | RR | **100** | 84.6 | 1/1 | **29/29** | — | 80.4 / 91.5 / 88.0 / 78.3 |
| 100 | grow | 66.7 | 90.3 | 1/1 | 19/29 | — | 90.7 / 94.1 / 90.4 / 86.0 |
| 119 | original | 100 | 94.4 | 323/323 | — | — | 96.9 / 98.6 / 91.3 / 90.8 |
| 119 | rank 2 | 100 | 87.0 | 323/323 | — | — | 93.7 / 92.0 / 80.8 / 81.3 |
| 119 | RR | 100 | 89.5 | 323/323 | — | — | 96.9 / 98.3 / 81.5 / 81.3 |
| 119 | grow | 100 | 94.2 | 323/323 | — | — | 97.2 / 98.3 / 90.6 / 90.8 |
| 208 | original | 92.9 | 91.3 | 774/776 | — | 210/281 | 97.6 / 89.6 / 86.5 / 91.5 |
| 208 | rank 2 | 94.2 | 86.9 | 774/776 | — | 223/281 | 96.3 / 84.2 / 80.1 / 87.1 |
| 208 | RR | 92.9 | 91.2 | 774/776 | — | 210/281 | 97.6 / 89.6 / 86.5 / 91.2 |
| 208 | grow | 92.9 | 90.9 | 774/776 | — | 210/281 | 97.6 / 89.2 / 86.9 / 89.8 |
| 213 | original | 84.5 | 76.3 | 197/198 | 23/24 | 197/272 | 91.1 / 77.5 / 73.4 / 63.1 |
| 213 | rank 2 | 86.3 | 64.6 | 197/198 | 24/24 | 205/272 | 83.4 / 66.6 / 59.6 / 48.7 |
| 213 | RR | 84.5 | 76.5 | 197/198 | 23/24 | 197/272 | 91.1 / 77.7 / 73.6 / 63.4 |
| 213 | grow | 84.3 | **78.6** | 197/198 | 23/24 | 196/272 | 91.1 / 77.7 / 76.6 / **68.8** |

Synthetic N = 1 patient (patient 1, seed 2, 30 per kind, 150 normal), 400 N baseline:

| Reading | PVC | Missed | ST↑ | Novel | N passed |
|---|---|---|---|---|---|
| original | 30/30 | **0/30** | 30/30 | 30/30 | 149/150 |
| rank 2 | 30/30 | **30/30** | 30/30 | 30/30 | 146/150 |
| rank 3 | 30/30 | 30/30 | 30/30 | 30/30 | 142/150 |
| RR, grow | as original | | | | |

Findings:
- **Missed beats at 400 N are a ceiling problem.** One baseline beat's drop in the QRS slots is as
  deep as an absent QRS. The second-largest drop recovers all 30 missed beats; on real records the
  same change costs 4–12 points of specificity (rank 2) and more for larger k (rank 9: 29–58%).
- **The RR token is what A beats needed on 100** (22 → 29 of 29) at 5 points of specificity. On
  213 and 208 it changes almost nothing: their A and F beats already differ in morphology.
- **Following only beats Leo passed is censored data.** Passed beats have drops at or below the
  current ceiling, so a ceiling taken over a rolling window of them can only fall. Measured
  (`Adapt::Ceiling`, `Adapt::Phase`, kept for comparison): 213 specificity 54.6% and 60.3%, Q4 34.6%
  and 42.3%. Keeping the baseline and adding passed beats (`Grow`) avoids the ratchet: 213 Q4
  63.1 → 68.8%, specificity 76.3 → 78.6%, with 1 F beat fewer. It helps, but it does not remove
  the drift.

## Status of the pieces

- Wavelet sensor: deterministic, exactly invertible Haar transform. Fixed quantization steps of 0.5,
  0.4, 0.3, 0.25 and 0.25 mV for a4, d4, d3, d2 and d1, and bins of ±24. The window's mean is
  removed first. Synthetic normal beats' tokenized bands reconstruct within 0.21 mV.
  Finer steps let ordinary noise drop as deeply as any anomaly.
- WFDB loader: header, format-212 and MIT `.atr` parsing are unit-tested on hand-built bytes and
  verified on the real records 100 and 119 (first value, checksum, PhysioNet's beat counts).
- Fixed while forking: Huey's `lengths` used to return silent zeros when faer did not converge. With
  737 never-fired tokens this collapsed the ruler to 0 for some patients. Lengths are now computed
  on the linked block, which is exact, and a failure is reported as an error.
