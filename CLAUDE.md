# galileo-signal: project and mathematical conventions

`galileo-signal` is a fork of Delacroix (branch `claude/review-fixes`,
commit 551bf3b) that applies the same non-Euclidean Hebbian core to
physiological signals: 1D waveforms (ECG) first, 2D (X-ray) and 3D (CT/MRI)
sensors later. The Delacroix rules below (§1–§12) are kept verbatim and stay
**binding**; §13 says how they carry over and what is new. Text-only parts of
§10–§12 (sentences, grammar, `SELF`, the app) do not apply here.

## 13. galileo-signal (requested by Oscar, December 2026)

- **Invariants kept exactly**: single-pass Hebbian learning, no
  back-propagation; no divisive normalisation anywhere (raw magnitudes,
  negative eigenvalues, imaginary distances kept); the tent kernel with
  `R = 3` and the `0.005` activation readout cut-off; the phase channel with
  the `START` anchor and the agreeing-pairs bonus; no HRR.
- **Sensors.** Raw data reaches the core only through `Sensor::encode`
  (deterministic, training-free) and comes back through `Sensor::decode`
  (the inverse transform). The core sees `Event { token, pos, slot }` only.
  Several events may share a position (gap 0, full tent weight) and a slot.
- **Two-stage readout (Oscar, December 2026).** The phase channel is the
  primary verdict: a sample with any slot past the baseline's ceiling is
  `ANOMALY`, otherwise `NORMAL_SINUS`. The criterion-pair geometry is a
  secondary, diagnostic readout.
- **Criterion pair.** Labelled references fire their anchor at every position
  of the sample (this re-admits labels, removed for text in §12, as Oscar
  asked). Both anchors are wired the same way. Wiring `ANOMALY` only where it
  diverges from the baseline skewed the anchors' lengths and was reverted. A
  sample is placed by Gower's out-of-sample rule, `x_k = Σ_j b_j c_jk / λ_k`
  with the signed eigenvalue (approved by Oscar: inverting the coordinate
  basis is not a normalisation). Axes with `|λ| ≤ eigen_tolerance · max|λ|`
  are rounding noise of zero and get coordinate 0. The readout is raw `d²` to
  both anchors; no sigmoid, softmax or probability. `d² < 0` to either anchor,
  or a broken triangle with the pair, is flagged ATYPICAL / NEEDS REVIEW
  rather than forced to a side.
- **Phase channel** learns from the unlabelled baseline only: it is the
  subject's own order. Localisation = the destructive drop (best rival's
  score − actual token's score) above the baseline's own ceiling per slot.
- Concepts with no links at all are decoupled: Huey's lengths are computed
  on the linked block (exact; it avoids faer `NoConvergence` on a large
  never-fired vocabulary). A solver failure is an error, never zeros.

---

# Delacroix conventions (inherited)

This repository is Oscar Gradisar's Delacroix (formerly Annie): a Hebbian text network
(CATPAC lineage) whose concepts live in a Galileo space (Joseph Woelfel's
metric multidimensional scaling), extended with Edward Fink's spring and
oscillation dynamics. Oscar is Joseph Woelfel's grandson. Woelfel's own source
code (Galileo, CATPAC/Pony, Huey) is the reference implementation.

The rules below are **binding**. They override defaults, "best practices" and
your own judgement. If a task seems to need breaking one, stop and ask Oscar
first; do not work around it quietly.

## 1. The space is non-Euclidean. Always.

- Build coordinates with classical metric scaling (Young–Householder 1938,
  Torgerson 1958): one full eigendecomposition of the scalar-product matrix.
- Keep **every** eigenvector and eigenvalue, positive (real axes) and negative
  (imaginary axes). Never drop, zero, clip, square-root-away, or "repair"
  negative eigenvalues, and never truncate to the real axes for convenience.
  **This rule shall not be broken.**
- No non-metric MDS, no iterative embedding (sklearn MDS, SMACOF, t-SNE, UMAP,
  force layouts or similar) as a substitute for the eigendecomposition.
- Centre globally (classical double-centring / grand-mean centring, as in
  Woelfel's code). Never mean-centre coordinates dimension by dimension.
- The round trip must hold: coordinates on all axes must rebuild the
  distances or scalar products they came from.

## 2. No normalising distances or scalar products.

- Do not rescale the matrix that feeds the eigendecomposition by anything
  computed from the data: no dividing by the maximum, no min–max scaling, no
  z-scores, no unit-length / cosine profile vectors, no per-row normalisation.
- A fixed constant unit that multiplies every entry identically (for example
  `criterion_distance = 100`) is a unit, not a normalisation. Any factor taken
  from the data is forbidden.
- If something is ambiguous (for example a frequency adjustment such as
  dividing links by √(nᵢnⱼ)), ask Oscar before keeping or adding it.
- Do not add these in. They are fixes for back-propagation models, not for
  this Hebbian model.

## 3. No Procrustes rotation.

- Never rotate, reflect or translate one space to fit another (orthogonal
  Procrustes, least-squares alignment, SVD rotation). Differences between
  spaces are the signal, not noise.
- Compare spaces, and measure concept motion over time, with quantities that
  do not depend on orientation: distances and scalar products between
  concepts, eigenvalue spectra, warp.

## 4. Hebbian learning only.

- Links are learned Hebbian-style ("fire together, wire together"). No
  back-propagation or gradient-descent training of the network or the map.
- Keep the **directed** link matrix W (A → B is not B → A: "ice → cream" is
  common, "cream → ice" is rare). Symmetrise only where the map needs a
  symmetric matrix, and never throw the asymmetric part away.

## 5. Two different "imaginaries". Keep both. Never mix them.

- **Geometric imaginary axes:** dimensions with negative eigenvalues, that is
  the metric signature of the Galileo space.
- **Oscillator phase:** each concept's oscillation state (amplitude and phase),
  often written as a complex number.
- These are different things and must have different types in code. Never
  store one in the other's complex numbers, never combine them in one
  operation by accident, and never remove either one.

## 6. Along imaginary axes, springs push. That is intended.

- Forces and distances follow the space's signature. A spring that pulls two
  concepts together along real axes pushes them apart along imaginary axes.
- This is **not a bug**. It is the instability that splits concepts into
  emergent groups (compare oscillation death / Turing instabilities on
  networks). Do not damp it out, clamp it or "stabilise" it by deleting or
  flattening imaginary axes.

## 7. Concepts are vectors, not points.

Each concept has:
- a **position**: its Galileo coordinates on every axis, real and imaginary;
  changes slowly, through learning;
- a **mass**: how much the concept means (Woelfel & Fink 1980; Fink &
  Kaplowitz: mass grows with the number of meanings or attributes);
- an **oscillation state**: amplitude (how much it is in play right now) and
  phase; changes fast, and is the thinking itself.

Both magnitudes, mass and amplitude, are kept. Concepts swinging in step are
"thought together". Concepts whose oscillation dies have settled (a decision).
A new message restarts the swinging.

## 8. Organisation must emerge from the math.

Do not add organiser, controller or "tensor" neurons to impose groupings.
Groups, clusters and decisions should emerge from the links, the geometry and
the dynamics.

## 9. Working with Oscar

- Oscar's ideas may depart from Woelfel's. Test them against data; do not
  overrule them by appeal to convention.
- Every change to measurement or geometry is reported with numbers: warp,
  number of real and imaginary axes, round-trip error on all axes, split-half
  reliability.
- Woelfel's reference material (Huey package, Fortran sources, Fink papers)
  lives outside the repository (on Oscar's PC: `Hebbian Models\Reference`).
  Do not commit it. Oscar permits running its programs, compiled binaries
  included, for reference runs.

## 10. Design decisions (decided by Oscar, November 2026)

These were decided by Oscar. Keep them; do not reopen them without asking him.

**The map (link → map route).** (The self-link and diagonal rules here are
superseded by §12.)
- Each concept's self-link is *measured while reading*, as Pony's `hebb`
  does since January 1993 (`win += av_i·av_j·h` including `i = j`): a concept
  co-firing with itself adds its activation squared. This is the diagonal of
  the scalar-product matrix, each concept's squared vector length.
- **No frequency adjustment.** Links are not divided by √(nᵢnⱼ): that turns
  links into correlations and puts every concept on a unit hypersphere (a
  normalisation). Frequency is carried by vector length and mass instead.
- Distances by Woelfel's triangle rule from the symmetric part `S` of the
  measured links, measured diagonal included:
  `d²(i,j) = S(i,i) + S(j,j) − 2·S(i,j)`. A negative `d²` is an imaginary
  distance and is kept.
- Torgerson: global double-centring, one full eigendecomposition, every
  eigenvector kept. Round trip: the coordinates on all axes rebuild `d²`.
- Huey's computed diagonal (`export_S`, with and without its square root) and
  the old measured rule without its normalisation stay as non-default options
  for comparison only.

**Thinking (spreading activation).** No divisive normalisation: the option
that divided each neuron's input by the network's total activity
(`spread_normalize`) is removed (decided by Oscar). Activation is bounded by
the transfer function, as in Pony's `cycle`.

**Comparing spaces.** No Procrustes anywhere. A concept's motion between
trainings is the change in its distances (and scalar products) to the other
concepts; spaces are compared by distances, scalar products, eigenvalue
spectra and warp.

**Concepts.** Each concept is a vector with a *position* (Galileo coordinates
on every axis; slow, changed only by learning), a *mass*, and an *oscillation
state* (amplitude and phase; fast; this is the thinking). The clock is the
system's own cycles, not seconds or words.
- **Mass is vector length**: √(measured self-link), the square root of the
  concept's diagonal entry in the scalar-product matrix *before centring*.
  Not `1 + rate · occurrences`.

**Fink's dynamics.**
- Every link is a spring, `F = K·(d_eq − d)`. The rest length `d_eq` is the
  two concepts' distance in the Galileo space. The stiffness `K` is
  **recency**: stiff when fresh, decaying with time since the link was last
  strengthened along a decelerating exponential (Ebbinghaus; Fink &
  Kaplowitz 1993 §II.A.2). Recency never changes the rest length. As `K`
  falls an oscillating system becomes overdamped and settles. This
  **replaces** Woelfel's shrinking-space forgetting, which is removed.
- Forces act axis by axis with the space's signature: pull along real axes,
  push along imaginary axes. Runaway motion is bounded only by damping and
  the model's own nonlinearity, never by removing or flattening axes.
- A concept's effective `K` is the sum of the stiffnesses of its springs;
  its natural frequency is √(K/m).
- The training text's links are the anchoring springs. A message adds a
  message spring with the rest length the message implies. At equilibrium a
  belief moves by `ΔP = K_message·D / (K_anchor + K_message)` (Fink 2002,
  eq. 2); the simulation must reproduce this.
- **Credibility must emerge.** No per-speaker weights, no credibility
  parameter. A speaker is just another concept; its messages' stiffness
  follows from what was learned (its link to `SELF`, the accumulated
  information behind it: Saltiel & Woelfel's inertia, Fink's anchoring).
- **Two ways to settle, both kept**: damping (oscillates when `C² < 4Km`,
  settles smoothly otherwise) and oscillation death (the network freezes the
  swinging and concepts split into stable groups). The negative links that
  global centring produces are the inhibition the Turing pattern needs; do
  not clip them. Report which one ended each settling.
- Production reasoning spreads activation from external input. Each message can drive Fink cycles.
  Generated sentences never become observations or self-reinforcing exposures. Resonance
  experiments belong to the research harness.
- **Attitudes are distances to `SELF`.** A decision is the alternative
  nearest `SELF` once the swinging has settled.
- **Three imaginaries, three types, never mixed**: geometric imaginary axes
  (negative eigenvalues), oscillator phase, and the skew-symmetric part of
  `W` (purely imaginary eigenvalues).
- **No organisers.** Groups are read out (phase-locked sets, settled
  concepts, the oscillation-death split), never imposed.
- Annie used formulation B (superseded for production by §11), a Stuart–Landau oscillator per concept with frequency √(K/m).
  The spring-only formulation and alternative map rules are research comparisons.
- Importing a corpus automatically trains the map and the count-based grammar. The application
  returns one generated response and exposes scientific readouts under Settings → Advanced.
- Preserve the magnitude of each negative eigenpair exactly as measured. Keep signed near-null
  components in model coordinates. Any camera fit or zoom is solely for display.

## 11. Delacroix (decided by Oscar, December 2026)

These supersede the parts of §5, §7 and §10 that make Fink's oscillators part
of production. Keep them; do not reopen them without asking Oscar.

- **No spring or oscillator simulation in production.** Messages move concepts
  straight to their final destination by Woelfel's Galileo math: Saltiel &
  Woelfel's inertia rule, `x' = (m·x + F·P)/(m + F)`, applied axis by axis with
  the signature (toward `P` on real axes, away on imaginary axes, §6). One
  step, no time step, no damping constant, no settling loop
  (`Dynamics::shift` / `converge_on` / `move_to_destination`).
- The Fink layer (`fink.rs`, both formulations) stays in the code as a
  research comparison only. It is off by default and is not offered in the
  app's settings.
- Rules §1–§4, §6 and §8 are unchanged: every eigenvalue kept, no
  normalisation, no Procrustes, Hebbian only, directed `W` kept.

## 12. One way of thinking (decided by Oscar, December 2026)

These supersede the conflicting parts of §7, §10 and §11. Keep them; do not
reopen them without asking Oscar.

- **No self-links.** Hebb's rule never wires a neuron to itself; `W` has a
  zero diagonal. A diagonal measured while reading makes the scalar products
  a sum of outer products `a aᵀ` (positive semidefinite), so the map is
  always flat (0 imaginary axes, warp 1). That rule is removed.
- **The map**: Huey's computed diagonal without the square root,
  `S_ii = Σ_k |λ_k| v_ik²` from the eigendecomposition of `W`, then the
  triangle rule `d² = S_ii + S_jj − 2 S_ij` × the criterion unit, global
  double-centring, one eigendecomposition, every axis kept. Mass is vector
  length `√S_ii`. Measured on The Green Mile (1000 neurons): 788 real and 212
  imaginary axes, warp 1.0749, round trip 3.8e-13 on every axis, split-half
  reliability 0.929.
- **Reading**: Oscar's sharp local kernel. Every pair of different words
  `g < R` apart wires with `learning_rate · (1 − g/R)`, R = `link_radius` = 3;
  nothing beyond R (no decaying tail, no flat box edge). Measured against
  CATPAC's box on The Green Mile: 218 vs 212 imaginary axes, warp 1.105 vs
  1.075, split-half r 0.923 vs 0.929, and spreading activation predicts the
  next content word 0.037 vs 0.006 (top 1), 0.081 vs 0.029 (top 5). The
  smooth fading windows and the box are removed.
- **Removed**: the `SELF` concept, attitudes and decisions, significant
  others ("import a speaker"), labels and credibility, Fink's layer (springs
  and oscillators), the other distance rules, raw spreading, transfer-function
  choices, presets, link recency, weight decay and sentence-boundary weights.
  They are in git history.
- **Phase channel** (`phase.rs`, Oscar's idea): inside a sentence every word
  has a slot (START at 0); a link `A → B` adds `e^(iπm·gap/reach)` for each
  color `m`, so it stores relative gaps. Filling slot `k + 1`, each word said
  turns its links back by the gap it would now have and votes (nearer words
  weigh `order_decay^(gap−1)`); right gaps add in phase, wrong ones cancel.
  Votes that agree bind: the score is `Σ v_k + Σ_{k<l} v_k·v_l` (each vote
  plus every agreeing pair; nothing divided; START counts as a word, so a
  one-word prompt still has a pair). Its own type, never mixed with the
  geometric imaginary axes (§5). Measured (reach 8, 8 colors): next token
  top-1 0.146 (additive votes alone 0.141) vs the counted 5-gram's 0.198;
  next content word top-5 0.237 vs `F`'s 0.120.
- **Not adopted** (measured, December 2026): the coherence ratio
  `|Σz| / Σ|z|` (divides by the data; §2). Holographic phrase binding (HRR,
  hashed phases per word and slot, phrase keys of order 2–5, Hebbian rows):
  best next token 0.147 at 4096 phases per word (≈32 KB per word), content
  top-5 0.247; weighting longer phrases up made it worse (order 5: 0.074).
  It is lossy phrase counting, so it cannot beat the counter it imitates.

