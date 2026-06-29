# Milestone 0 — Results Note

**Paper 1: Gait-Conditioned Multi-View LiDAR Reconstruction for Occluded Shelf Inspection**
*Offline simulation, synthetic ray-traced shelf scene. All numbers below are from a
single verified run of `experiments/run_milestone0.py`; full data in
`results/milestone0_results.json`, figure in `results/figures/milestone0.png`.*

## The question

Does gait-induced body motion make more of an occluded shelf observable than a static
or stabilized (smoothed) viewpoint? Four conditions, identical scene and LiDAR
(90°×40° FOV, 1° resolution, 3 m range), shelf ROI voxelized at 3 cm (47×40×12 =
22,560 voxels; 18,486 cavity, 8,016 deep, 520 hidden near-face voxels):

- **A — static**: one frozen pose at mid-pass.
- **B — trot**: Go2 trotting past the shelf, 40 scans (bob ±4 cm, pitch ±5°, roll ±3°).
- **C — smoothed**: the same 40 scans over the same lateral pass with the oscillation
  removed (constant height, zero pitch/roll) — the "$150 linear-slide" control.
- **D — phase**: B's scans attributed across 8 gait-phase bins.

## Headline result

| Metric (fraction observed) | A static | B trot | C smoothed |
|---|---:|---:|---:|
| Cavity coverage | 0.260 | **0.710** | 0.654 |
| Deep-region coverage (x ≥ 0.80 m) | 0.145 | **0.713** | 0.633 |
| Hidden-object recall (back-row near-faces) | 0.079 | **0.496** | 0.467 |

**Trotting motion substantially increases observability of the occluded shelf.**
Relative to a single static viewpoint, the trot recovers **+0.449** more of the cavity,
**+0.567** more of the deep region, and **+0.417** more of the hidden back-row faces.
The effect is real and large, and it is strongest exactly where it matters — the deep,
hard-to-see region. The static slice (figure panel c) catches only a thin sight-line
through the gap between the front boxes; the trot slice (panel d) shows rays fanning up
and across to fill the deep cavity and reach the hidden faces.

## The reviewer-trap number, reported honestly

The decisive comparison is **trot vs. smoothed control** (same frame count, same lateral
parallax — verified by a unit test — so only the high-frequency angular oscillation
differs). The trot wins, but by a **modest margin**:

| trot − smoothed | value |
|---|---:|
| Cavity | **+0.056** |
| Deep region | **+0.080** |
| Hidden recall | **+0.029** |

This is the scientifically important nuance, and it should not be oversold. **Most of
the recovery over static comes from the lateral pass itself** (parallax that a wheeled
robot with a sideways-moving or slide-mounted sensor could in principle also obtain):
the smoothed control already reaches 0.65 cavity coverage. The *specific* contribution
of the gait oscillation — the torso pitch/roll angular diversity a linear slide cannot
reproduce — is a **further +5.6 points of cavity coverage and +8.0 points in the deep
region**. The benefit is consistent with the thesis (angular, concentrated in deep
geometry) but it is incremental on top of parallax, not the bulk of the effect.

## Phase attribution (why "gait", not just "more frames")

The union of observed voxels is identical with or without phase binning — same rays.
Phase conditioning earns its place through *attribution*: do distinct gait phases reveal
distinct regions? Leave-one-out marginal gain over the 8 bins says **yes, modestly**:

- **Cavity**: summed leave-one-out unique coverage = **0.057** — i.e. ~5.7% of the
  cavity is revealed by individual phases that no other phase covers. The two opposite
  pitch extremes (bins ~0 and ~4) dominate (≈0.018 each, figure panel b), which is the
  expected signature of nose-up vs nose-down sight lines reaching different geometry.
- **Deep region**: leave-one-out sum = **0.105** — phase diversity matters *more* in the
  deep region, as the thesis predicts.
- **Hidden faces**: leave-one-out sum = **0.029**.

So the recovered coverage is genuinely *caused by pose diversity from gait*, not merely
by collecting more frames — but the magnitude is modest, and the honest framing is that
phase attribution corroborates the mechanism rather than carrying the headline.

## Gait-phase estimator

On hardware the phase is not given and must be recovered from the base signal. The
band-pass + Hilbert estimator tracks a realistically-sampled (200 Hz) torso-pitch
signal with a circular RMSE of **12.9° (0.225 rad)** against sim ground truth — small
relative to the 45° width of an 8-way phase bin, so binning on the estimated phase is
viable off-sim. (Milestone 0 itself bins on the known sim phase; this validation is the
evidence the real-robot path is sound.)

## Verdict and implications

**Trot beats both static and the smoothed control** (recovery gain +0.450 cavity,
smoothed delta +0.056 cavity). The Paper 1 thesis holds directionally in simulation:
treating gait oscillation as a multi-view sampler recovers occluded shelf geometry with
zero added hardware, and the advantage is angular and concentrated in the deep region —
the part of the "why a quadruped?" defense that a linear slide cannot replicate.

The honest caveat that should shape next steps: the gait-specific advantage over a
stabilized pass is **modest (~6–8 coverage points)**, with the larger share of recovery
coming from lateral parallax. Before committing to the full ROS2/Isaac pipeline, the
result needs a robustness check that the smoothed-control delta survives and ideally
grows under harder conditions. Recommended sensitivity sweeps:

1. **Oscillation amplitude** — sweep pitch/roll/bob toward and beyond the stock Go2's
   real trot envelope; confirm the delta scales with angular amplitude (the mechanism).
2. **Occlusion difficulty** — taller front lip, deeper/tighter front-row occluders,
   narrower gaps; the smoothed-control delta should widen as straight-ahead sight lines
   are choked off.
3. **Standoff and FOV** — the angular benefit should depend on geometry; map where it is
   largest.
4. **Phase-bin resolution and gait gaits** — more bins / different gaits (walk vs trot)
   to test the attribution signal.

If the smoothed-control delta holds or grows under (1)–(2), proceed to Phase 2 (ROS2
Humble nodes + Isaac scene), reusing this verified core unchanged behind the
`visibility_field_node`. If it collapses toward zero in harder scenes, that is a
critical early finding worth knowing before the hardware investment — the kind of
negative result this milestone exists to surface.

---
*Reproduce:* `python experiments/run_milestone0.py` (writes the JSON + figure);
`python tests/test_core.py` → 7/7 pass.
