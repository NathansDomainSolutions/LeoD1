# galileo-signal

The Delacroix non-Euclidean Hebbian core, without the text, applied to physiological waveforms.
Raw data enters only through a `Sensor`, so the same manifold can take 1D signals (ECG, first), 2D
patches (X-ray) or 3D voxels (CT/MRI).

Forked from [Delacroix](https://github.com/NathansDomainSolutions/Delacroix) `claude/review-fixes`
(551bf3b) with history. Mathematical conventions: [CLAUDE.md](CLAUDE.md) (§13 for this fork).

## Layout

| Crate | What |
|---|---|
| `galileo-core` | `Sensor` / `Event` interface, tent-kernel Hebbian links (R = 3, single pass), Huey diagonal + triangle rule + full-signature Torgerson space, phase channel (`START`, agreeing pairs), spreading activation (0.005 cut-off), `Manifold`, `CriterionPair` |
| `galileo-ecg` | Haar `Wavelet1DSensor` (encode/decode), synthetic ECG with injected PVC / missed beat / ST elevation / novel artifact, MIT-BIH WFDB loader stub, N = 1 evaluation |

```sh
cargo test --release                                       # 37 tests; 3 open targets ignored
cargo test --release -- --ignored                          # the open targets (currently failing)
cargo run --release -p galileo-ecg --example n1_report     # the two-stage readout
```

## N = 1 result (patient 1, seed 2, 30 held-out beats per kind)

Training: 200 unlabelled normal beats, plus 15 `NORMAL_SINUS` and 15 `ANOMALY` references
(5 PVC, 5 missed, 5 ST). The novel artifact is never shown.

Map: 842 concepts, 458 real and 384 imaginary axes, warp 1.0344, round trip 5.3e-15 on every axis.
Ruler d²(NORMAL_SINUS, ANOMALY) = 331.6.

| Kind | Phase: beats flagged | Deepest drop in true region | Criterion verdicts | d² < 0 |
|---|---|---|---|---|
| normal | 0/30 | — | NORMAL_SINUS 30 | 0 |
| PVC | 30/30 | 30/30 | ANOMALY 30 | 0 |
| missed beat | 30/30 | 30/30 | NORMAL_SINUS 27, ANOMALY 3 | 0 |
| ST elevation | 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |
| novel artifact | 30/30 | 30/30 | NORMAL_SINUS 30 | 0 |

Checked on patients 3, 7, 42 and 1000:
- Phase localisation of PVC, ST elevation and the novel artifact was 30/30 every time.
- Normal beats were flagged in 0 to 4 of 30.
- Missed beats ranged from 1/30 to 30/30. A flat QRS is "too expected" for the phase channel.

The criterion pair separates normal beats from PVCs on every patient. It does not yet move ST
elevation or missed beats toward `ANOMALY`, and never flags the novel artifact as ATYPICAL.

## Open question: placing a sample against the anchors

- **Pairwise distances can't be imaginary.** With Huey's diagonal, the triangle-rule d² between two
  concepts is always ≥ 0 (proof in `criterion.rs`). So only a sample that is *placed* in the space,
  rather than added to it as a concept, can reach d² < 0 to an anchor.
- **Adding the sample as a concept says nothing.** A sample and an anchor that never fired together
  are `S_ii + S_jj` apart, whatever the sample looks like.
- **Spreading saturates.** CATPAC spreading clamps every anchor at exactly 0.150 for every kind of
  beat, so the network's own evocation cannot tell the anchors apart.
- **The current placement** is the activation-weighted *sum* of the evoked concepts' vectors. It
  puts every sample about 5e5 from both anchors, against a ruler of 332.
- **Two variants were tried and not adopted.** Dividing by total activation (a centroid) breaks
  "no divisive normalisation". Scaling by the fixed learning-rate unit is allowed. Both sent
  everything, PVC included, to `NORMAL_SINUS`.

This needs Oscar's decision before it changes.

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
