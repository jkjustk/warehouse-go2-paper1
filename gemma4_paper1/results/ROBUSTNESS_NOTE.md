# Robustness Sweep — Results Note (and a critical early finding)

**Paper 1 — follow-up to Milestone 0.** All numbers below are from a verified run of
`experiments/run_robustness_sweep.py`; raw data in `results/robustness_results.json`,
figure in `results/figures/robustness.png`. In every configuration the trot and the
smoothed control are generated from one `GaitParams`, so they share frame count and
lateral pass exactly — each `trot − smoothed` delta isolates the high-frequency
oscillation, nothing else.

## Why this sweep

Milestone 0 found a positive but modest smoothed-control delta (+0.056 cavity coverage).
The results note flagged the decisive follow-up before any hardware investment: confirm
that this delta (i) is genuinely caused by gait motion and scales with its amplitude,
(ii) is driven by the **angular** pitch/roll oscillation that underpins the
"why a quadruped, not a \$150 vertical slide" defense (prompt §2.4), (iii) widens as the
shelf gets harder to see into, and (iv) rests on stable phase attribution.

Two of those four checks pass. **One fails, and it is the most important one.**

## 1. The effect is real and gait-caused — but it saturates

Scaling all oscillation amplitudes together (×stock Go2):

| amplitude scale | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---:|---:|---:|---:|---:|
| smoothed delta, cavity | +0.000 | +0.031 | +0.044 | +0.052 | +0.053 |

With **zero** oscillation the delta is **exactly 0.000** — the clean falsification point:
the trot becomes the smoothed control and the advantage vanishes, confirming the effect
is caused by gait motion and not by any bookkeeping difference. The delta rises with
amplitude but **saturates by ~1.5× stock** — more gait motion stops helping once the
rays already reach the reachable cavity.

## 2. CRITICAL FINDING: the advantage is NOT "primarily angular"

Decomposing the oscillation at stock amplitude (delta vs the fully-stabilized control):

| component | cavity | deep | hidden |
|---|---:|---:|---:|
| none (bob = pitch = roll = 0) | +0.000 | +0.000 | +0.000 |
| **vertical only (bob)** | **+0.042** | **+0.062** | +0.021 |
| **angular only (pitch + roll)** | **+0.026** | **+0.060** | +0.012 |
| full gait | +0.044 | +0.070 | +0.015 |

The thesis (§2.4) claims the gait advantage is *primarily angular*, because a linear
slide can change sensor height but cannot add torso pitch/roll. **This scene does not
support that claim.** Vertical bob alone contributes as much as (cavity) or essentially
the same as (deep) the angular oscillation.

The honest "vs a \$150 vertical slide" number is **full − vertical-only** — what pitch and
roll buy *on top of* the height variation a slide already provides:

> **Slide-proof margin: +0.002 cavity, +0.008 deep, −0.006 hidden — effectively zero.**

In other words, in the current scene/sensor setup a vertical slide on a wheeled robot
would reproduce **nearly all** of the trot's benefit. The pitch/roll oscillation — the
quadruped-specific part of the argument — adds almost nothing once vertical motion is
present. This directly undercuts the central "why a quadruped" defense as currently
framed. **This is exactly the kind of decisive early finding this milestone exists to
surface, and it should reshape the paper before any hardware work.**

## 3. The delta does not reliably widen with difficulty

Smoothed delta across the occlusion ladder (raised lip, narrower gap, deeper hidden boxes):

| difficulty | deep delta | hidden-recall delta |
|---|---:|---:|
| easy | +0.078 | +0.000 |
| default | +0.070 | +0.015 |
| hard | +0.102 | +0.023 |
| very_hard | +0.054 | +0.000 |

Non-monotonic: the delta peaks at "hard" and then **collapses at "very_hard"** (lip at
sensor height, no gap, hidden boxes pushed deep). When occlusion is extreme, the gait
oscillation no longer rescues visibility — neither viewpoint set reaches the deep faces,
so the advantage shrinks. Hidden-object recall delta is near zero at both extremes. Gait
helps in a middle band of difficulty, not in the worst cases.

## 4. Standoff is the strongest, cleanest lever

| standoff (m) | 0.50 | 0.70 | 0.90 | 1.10 |
|---|---:|---:|---:|---:|
| smoothed delta, cavity | +0.037 | +0.044 | +0.069 | +0.112 |

The delta **triples** from 0.5 m to 1.1 m: farther back, the same angular/vertical
oscillation sweeps the ray over the lip through a larger arc, so the multi-view benefit
grows. This is a deployment knob worth exploiting and the most robust positive in the
sweep.

## 5. Phase attribution is stable and meaningful

Sum of leave-one-out unique coverage vs number of phase bins:

| bins | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| cavity | 0.098 | 0.077 | 0.056 | 0.056 | 0.055 |
| deep | 0.170 | 0.136 | 0.104 | 0.104 | 0.103 |

Coarse binning overstates uniqueness; the estimate converges and is **stable for k ≥ 8**
(~0.055 cavity, ~0.103 deep). Distinct gait phases do reveal distinct regions, more so in
the deep region. Caveat consistent with §2 above: this attribution measures pose
diversity from the *whole* gait (vertical + angular), not specifically the angular part.

## Verdict and recommendation

| check | result |
|---|---|
| Caused by gait motion (delta→0 at zero amplitude) | **PASS** |
| Scales with amplitude | PASS (but saturates ~1.5×) |
| **Primarily angular / beats a vertical slide** | **FAIL** (slide-proof margin ≈ 0) |
| Widens as shelf gets harder | FAIL (non-monotonic, collapses at extreme) |
| Phase attribution stable | PASS (k ≥ 8) |

The gait-as-multi-view-sampler effect is real, reproducible, and well-characterised — but
in this scene its benefit is carried by **vertical** body motion, which a cheap linear
slide reproduces. The quadruped-specific **angular** advantage, which the paper's defense
rests on, is essentially zero here. Before committing to the full Isaac/hardware pipeline,
two honest paths:

1. **Reframe** the contribution as *opportunistic, zero-added-hardware multi-view sampling
   (vertical + angular)* and adopt an explicit **vertical-slide control** (height
   oscillation, zero pitch/roll) as the fair baseline — reporting the slide-proof margin
   directly — rather than leaning on the "primarily angular" claim.
2. **Find the regime where angular truly dominates.** The current setup (sensor at mid-lip
   height, wide 40° vertical FOV) lets height alone clear the lip, so pitch is redundant.
   A targeted scene study should isolate *pitch-necessary* geometry: a low sensor stance
   looking up under a high lip at deep low items; a narrower vertical FOV so pitch
   meaningfully re-aims the beam; or stacked vertical-and-lateral occluders whose far faces
   are only exposed at oblique pitch. If the slide-proof margin stays near zero there too,
   that is a strong, publishable negative that redirects the project (toward Paper 2/3's
   active-posture information gain, where commanded pitch is the point).

Recommended next code step: add an explicit `vertical_slide` trajectory to the harness so
every future run reports the slide-proof margin as a first-class metric, and run the
pitch-necessary scene study above.

---
*Reproduce:* `python experiments/run_robustness_sweep.py`
(writes `results/robustness_results.json` + `results/figures/robustness.png`).
