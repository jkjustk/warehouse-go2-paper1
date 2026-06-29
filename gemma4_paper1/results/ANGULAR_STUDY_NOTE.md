# Angular Study — Results Note (the "fix" for the two failed checks)

**Paper 1 — fair re-test of the quadruped-specific angular advantage, plus the
methodology fixes flagged after the first robustness sweep.** Numbers from a verified
run of `experiments/run_angular_study.py`; raw data in
`results/angular_study_results.json`, figure in `results/figures/angular_study.png`.

Two things were addressed. Neither is a tuning of the result — both are corrections to
how the hypothesis was *tested*. The decisive metric is the **slide-proof margin**:

> `slide_margin = coverage(trot) − coverage(vertical_slide)`

where `vertical_slide` (new, `gait_visibility.slide_control`) reproduces the trot's
exact vertical bob and lateral pass but holds the sensor **level** (zero pitch/roll). So
the margin is precisely what the quadruped's angular oscillation buys *over a $150
vertical slide* — the number the "why a quadruped" defense actually rests on.

## Fix 1 — artifact in the difficulty sweep (targets were moving)

The first sweep raised occlusion *and* pushed the hidden target boxes deeper at each
level, so coverage fractions weren't comparable across levels. Corrected: hold the
targets **fixed**, vary only the occluders (lip height, front-box gap), and also report
**absolute** observed deep-voxel counts.

| difficulty (fixed targets) | trot − smoothed (deep) | **slide-proof margin (deep)** | obs. deep voxels: trot / slide (of 8016) |
|---|---:|---:|---:|
| easy | +0.039 | **+0.001** | 6404 / 6392 |
| default | +0.060 | **+0.011** | 6283 / 6193 |
| hard | +0.138 | **+0.019** | 4947 / 4798 |
| very_hard | +0.054 | **+0.004** | 1286 / 1254 |

Findings, honestly:
- The earlier conclusion **holds, and was not an artifact**: with fixed targets and a
  wide (default 40°) FOV, the slide-proof margin is ~0 at every difficulty (≤ +0.019).
  The trot's advantage over the stabilized control is real but **vertical** — the slide
  matches trot's deep coverage to within ~1–3% of voxels at every level.
- The non-monotonic shape is **real physics**, not a counting artifact: at `very_hard`
  (lip at sensor height, no gap) both trot and slide collapse to ~1280/8016 deep voxels —
  gait does not rescue an essentially sealed shelf.

## Fix 2 — the angular test was unfair (wide FOV makes pitch redundant)

Pitch cannot let a fixed-height sensor "see around" a near occluder — that needs height
or lateral parallax. What pitch *uniquely* provides is **elevation coverage at depth**.
With a wide 40° vertical FOV, a single pose already spans every elevation at depth, so
pitch adds nothing. The fair test sweeps the sensor's vertical FOV on a scene with deep
targets **stacked at three heights** (wide front gap, so lateral access is easy and the
binding constraint is elevation):

| vertical FOV | **slide-proof margin (deep)** | deep coverage static / slide / trot |
|---|---:|---:|
| 40° | +0.006 | 0.29 / 0.86 / 0.87 |
| 24° | +0.006 | 0.29 / 0.86 / 0.87 |
| 12° | +0.002 | 0.28 / 0.86 / 0.86 |
| **6°** | **+0.134** | 0.20 / 0.72 / 0.85 |
| **3°** | **+0.323** | 0.13 / 0.49 / 0.81 |

And on the narrow-FOV (6°) stacked-target scene, the trot recovers **77.3%** of the
hidden target faces vs the slide's **63.3%** (margin +0.140 hidden, +0.134 deep).

**The quadruped-specific angular advantage is real and large — but only when the
sensor's vertical FOV is narrow (≲ ~10°).** As FOV narrows, the level vertical slide's
deep coverage collapses (0.86 → 0.49) because it can only look straight ahead at one
elevation, while the trot's pitch sweeps the narrow beam across elevations and holds
coverage high (0.87 → 0.81). Above ~12° FOV the advantage vanishes — the sensor already
has the angles.

## What this means for the Isaac / hardware decision

This is the decisive pre-hardware finding, and it is conditional, not a clean yes/no:

1. **The angular claim's validity hinges on the Go2's actual sensor geometry.** If the
   deployed LiDAR has a wide vertical FOV (many 4D/360° units span 40–60° vertically),
   gait pitch is largely **redundant** and the honest contribution is *opportunistic,
   zero-added-hardware vertical + lateral multi-view sampling* — a real but weaker claim,
   and one a vertical slide partially rebuts. If the usable vertical coverage at depth is
   narrow (a narrow-band sensor, the front depth camera's limited range, or only a few
   vertical lines landing on the shelf at working distance), the angular advantage is
   genuine and substantial.

2. **Likely the more realistic mechanism is beam SPARSITY, not FOV extent.** This study
   varied FOV *extent* at fixed angular resolution. Real LiDARs (e.g. 16/32-line, or
   Livox non-repetitive) have wide FOV but **sparse** vertical sampling at depth, so deep
   targets fall between beams. Body pitch would *dither* those beams to fill the gaps —
   an effect this study does not yet model but which could deliver the slide-proof margin
   even on a wide-FOV sensor. **Recommended next step before hardware:** a sparsity study
   that models the actual Go2 beam pattern (vertical line spacing / non-repetitive scan)
   rather than FOV extent, and reports the slide-proof margin for that pattern.

3. **Decision gate.** Pull the Go2 LiDAR's vertical FOV and beam pattern; run the
   sparsity study with those numbers. If the slide-proof margin is meaningful for the
   real sensor → proceed to the Isaac/hardware runs with the angular framing intact. If
   it stays ~0 for the real sensor under both FOV and sparsity → reframe Paper 1 around
   opportunistic multi-view (honest, still novel for legged retail) and move the
   active-angular emphasis to Paper 3 (commanded posture / information-gain MPC), where
   deliberately commanded pitch — not incidental gait pitch — is the contribution.

## Verdict table

| check (re-tested fairly) | result |
|---|---|
| Difficulty result was a target-count artifact | NO — slide-proof margin ~0 confirmed with fixed targets |
| Difficulty non-monotonicity is real | YES — extreme occlusion collapses both trot and slide |
| Angular advantage exists at all | **YES — but only at narrow vertical FOV (≲10°)** |
| Angular advantage at the default wide FOV | no (~0) — that benefit is vertical, slide-reproducible |
| Decision needs the real sensor's FOV + beam pattern | YES — run the sparsity study next |

---
*Reproduce:* `python experiments/run_angular_study.py`
(writes `results/angular_study_results.json` + `results/figures/angular_study.png`).
New control + test: `gait_visibility/slide_control.py`, `tests/test_controls.py`.
