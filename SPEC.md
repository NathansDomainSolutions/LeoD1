# galileo-signal: mathematical specification

`galileo-signal` applies a non-Euclidean Hebbian network, whose concepts live in a Galileo space
(Woelfel & Fink, 1980), to physiological signals: 1D waveforms (ECG) first, 2D (X-ray) and 3D
(CT/MRI) sensors later. It is derived from the Delacroix text model (commit 551bf3b). The reference
implementations are Joseph Woelfel's Galileo, CATPAC/Pony and Huey programs.

The invariants below are normative. A change that would break one is a change to this
specification and must be decided explicitly, not made as an implementation detail.

## 1. The space is non-Euclidean

- Coordinates are built by classical metric scaling (Young & Householder, 1938; Torgerson, 1958):
  one full eigendecomposition of the scalar-product matrix.
- **Every** eigenvector and eigenvalue is kept, positive (real axes) and negative (imaginary axes).
  Negative eigenvalues are never dropped, zeroed, clipped, square-rooted away or repaired, and the
  space is never truncated to its real axes.
- No non-metric or iterative embedding (non-metric MDS, SMACOF, t-SNE, UMAP, force layouts) replaces
  the eigendecomposition.
- Centring is global (classical double-centring). Coordinates are never mean-centred dimension by
  dimension.
- **Round trip:** the coordinates on all axes rebuild the squared distances they came from.

## 2. No normalisation of distances or scalar products

- The matrix that feeds the eigendecomposition is never rescaled by anything computed from the
  data: no division by a maximum, min–max scaling, z-scores, unit-length or cosine profiles, or
  per-row normalisation.
- A fixed constant unit applied identically to every entry (`criterion_distance = 100`) is a unit,
  not a normalisation.
- Links are not divided by √(nᵢnⱼ) (that would turn links into correlations and put every concept
  on a unit hypersphere). Frequency is carried by vector length (mass).
- No divisive normalisation of activation or of phase scores.

## 3. No Procrustes rotation

Spaces are never rotated, reflected or translated to fit one another. Spaces, and concept motion
between trainings, are compared with orientation-free quantities: distances, scalar products,
eigenvalue spectra and warp.

## 4. Hebbian learning only

- Links are learned in a single Hebbian pass ("fire together, wire together"). There is no
  back-propagation or gradient-descent training of the network or the map.
- The directed link matrix `W` is kept (A → B is not B → A). It is symmetrised only where the map
  requires a symmetric matrix.
- **No self-links:** `W` has a zero diagonal.

## 5. Two kinds of "imaginary", never mixed

- **Geometric imaginary axes:** dimensions with negative eigenvalues (the metric signature).
- **Phase:** the complex phase of the order channel (§8).

They have different types in code, are never stored in each other's numbers, and are never
combined in one operation.

## 6. Organisation emerges from the mathematics

No organiser, controller or "tensor" neurons impose groupings. Groups are read out of the links,
the geometry and the phase channel.

## 7. The map

- **Reading (tent kernel).** Every pair of different events `g < R` grid units apart wires with
  `learning_rate · (1 − g/R)`, `R = link_radius = 3`; nothing beyond `R`.
- **Diagonal (Huey).** `S_ii = Σ_k |λ_k| v_ik²` from the eigendecomposition of `W` (no square
  root). Mass is vector length `√S_ii`. Concepts with no links are decoupled: lengths are computed
  on the linked block, which is exact. A solver failure is an error, never zeros.
- **Distances (triangle rule).** `d²(i, j) = (S_ii + S_jj − 2 S_ij) × criterion unit`. A negative
  `d²` is an imaginary distance and is kept.
- **Space.** Global double-centring, one eigendecomposition, every axis kept.
- **Reported with every change** to measurement or geometry: number of real and imaginary axes,
  warp (Σλ⁺ / Σλ), round-trip error on all axes, and split-half reliability where applicable.
- **Readout cut-off.** Spreading activation takes part in a readout only above 0.005.

Reference measurement (text model, *The Green Mile*, 1000 neurons): 788 real and 212 imaginary
axes, warp 1.0749, round trip 3.8e-13 on every axis, split-half reliability 0.929.

## 8. Phase channel (order)

- Inside a sample every event has a scan slot; a virtual `START` anchor occupies slot 0.
- A link `A → B` between events at slots `p < q`, `q − p ≤ reach`, adds `e^(iπm(q−p)/reach)` for
  every color `m`, so it stores relative gaps.
- Filling slot `k + 1`, each earlier event turns its links back by the gap it would now have and
  votes, weighted `order_decay^(gap−1)`. Right gaps add in phase; wrong ones cancel.
- **Agreeing pairs bind:** the score is `Σ v_k + Σ_{k<l} v_k·v_l`. Nothing is divided. `START`
  counts as an event, so a one-event history still has a pair.
- Not adopted: the coherence ratio `|Σz| / Σ|z|` (divides by the data, §2) and holographic reduced
  representations (HRR).

## 9. Sensors

- Raw data reaches the core only through `Sensor::encode` (deterministic, training-free) and comes
  back through `Sensor::decode` (the inverse transform). The core sees `Event { token, pos, slot }`
  only. Several events may share a position (gap 0, full tent weight) and a slot.
- Quantisation steps are fixed constants in signal units, never taken from the data.

## 10. Two-stage readout

1. **Primary: the phase channel.** It learns only from the subject's unlabelled baseline (the
   subject's own order). Per slot, the destructive drop is the best rival's score minus the actual
   token's score. A sample with any slot whose drop exceeds the baseline's ceiling for that slot
   is `ANOMALY`; otherwise `NORMAL_SINUS`. `decode()` of the events in those slots localises the
   finding on the raw signal.
2. **Secondary: criterion-pair geometry (diagnostic).** Labelled references fire their anchor at
   every position of the sample; both anchors are wired the same way. A sample is placed by
   Gower's (1968) out-of-sample rule, `x_k = Σ_j b_j c_jk / λ_k` with the signed eigenvalue
   (inverting the coordinate basis is not a normalisation). Axes with
   `|λ| ≤ eigen_tolerance · max|λ|` are rounding noise of zero and get coordinate 0. The readout is
   the raw signed `d²` to both anchors; no sigmoid, softmax or probability. `d² < 0` to either
   anchor, or a broken triangle with the pair, is flagged ATYPICAL / NEEDS REVIEW.

## References

- Gower, J. C. (1968). Adding a point to vector diagrams in multivariate analysis. *Biometrika*,
  55(3), 582–585.
- Torgerson, W. S. (1958). *Theory and Methods of Scaling*. Wiley.
- Woelfel, J., & Fink, E. L. (1980). *The Measurement of Communication Processes: Galileo Theory
  and Method*. Academic Press.
- Young, G., & Householder, A. S. (1938). Discussion of a set of points in terms of their mutual
  distances. *Psychometrika*, 3(1), 19–22.
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng.
  in Medicine and Biology*, 20(3), 45–50. Data: PhysioNet, https://physionet.org/content/mitdb/.
