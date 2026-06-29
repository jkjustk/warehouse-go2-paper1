# Beam-Sparsity Study — Results Note (the hardware go/no-go)

**Paper 1 — does gait pitch fill the gaps between sparse LiDAR beams?** Numbers from a
verified run of `experiments/run_sparsity_study.py`; raw data in
`results/sparsity_study_results.json`, figure in `results/figures/sparsity_study.png`.
All runs use a **wide 40° vertical FOV**, so the variable under test is beam *sparsity*,
not FOV extent. Decisive metric is again the slide-proof margin
`coverage(trot) − coverage(vertical_slide)` (trot and slide share frames, lateral pass,
and vertical bob; they differ only in pitch/roll).

## Why this is the realistic test

The angular study showed pitch helps only at narrow FOV. But real LiDARs aren't narrow —
they're wide-FOV with **few beams**, so at working depth the beams are spaced apart and
deep targets fall between them. At depth d, vertical bob shifts every beam landing point
by a constant ~±4 cm (~±1.4° equivalent), while body pitch re-aims every beam by ±5°. So
pitch should sweep sparse beams across a much larger vertical band than bob, filling
inter-beam gaps a level vertical slide cannot. This study measures exactly that.

## Result 1 — sparsity makes the angular advantage real (and large)

Wide 40° FOV, fixed spinning-LiDAR pattern, varying line count:

| vertical lines | **slide-proof margin, deep** | margin, hidden | deep coverage slide / trot |
|---|---:|---:|---:|
| 64 | −0.002 | +0.000 | 0.87 / 0.87 |
| 32 | +0.001 | +0.000 | 0.86 / 0.86 |
| 16 | **+0.146** | +0.100 | 0.68 / 0.83 |
| 8 | **+0.205** | +0.231 | 0.43 / 0.63 |
| 4 | **+0.239** | +0.254 | 0.10 / 0.33 |

With a dense beam set (≥32 lines) the margin is ~0 — pitch is redundant, exactly as at
wide FOV. But once the LiDAR is **sparse (≤16 lines)**, gait pitch delivers a **large,
slide-proof advantage** (+0.15 to +0.24 deep coverage, +0.10 to +0.25 hidden recall).
The level vertical slide's deep coverage collapses as beams thin out (0.87 → 0.10) while
the trot holds far more (0.87 → 0.33), because its pitch dithers the sparse beams across
elevations and the bob cannot. **The thesis mechanism is confirmed — in the regime that
matches real multi-line LiDAR hardware.**

## Result 2 — but a non-repetitive (Livox-style) sensor self-fills the gaps

At a sparse 8-line budget, comparing a fixed (spinning) pattern against a non-repetitive
pattern that re-jitters its beams every scan:

| 8-line pattern | slide-proof margin, deep | margin, hidden | deep coverage slide / trot |
|---|---:|---:|---:|
| fixed (spinning) | **+0.205** | +0.231 | 0.43 / 0.63 |
| non-repetitive (Livox-style) | **+0.025** | +0.008 | 0.72 / 0.75 |

A non-repetitive scanner already fills its own inter-beam gaps over the integration
window — the slide alone reaches 0.72 deep coverage (vs 0.43 with a fixed pattern), so
gait adds little (+0.025). **The gait advantage is large for a fixed-line spinning LiDAR
and small for a non-repetitive one.**

## The go/no-go decision — and an honest flag

The angular contribution is real, but its size is **entirely determined by the Go2's
actual LiDAR**, along two axes this study isolates:

| Sensor regime | predicted slide-proof margin (deep) | recommendation |
|---|---:|---|
| Dense (≥32 effective lines at depth) | ~0 | reframe; pitch redundant |
| Sparse fixed-line (e.g. 16-line spinning) | +0.15 … +0.24 | **GO** with angular framing |
| Sparse non-repetitive (Livox-style) | ~+0.02 | reframe / pivot to Paper 3 |

**Honest flag:** the Unitree Go2 EDU's bundled "4D LiDAR" is, in common configurations,
a **Livox-style non-repetitive** unit (e.g. Mid-360). If that is the deployed sensor and
the visibility field integrates over a window long enough for its scan to densify, this
study predicts the slide-proof margin is **small (~+0.025)** — i.e. the central angular
claim would be weak for the actual hardware, and most of the gait benefit (the vertical
and lateral multi-view) would be reproducible by a cheap slide/strafe. That would not
kill the project, but it should reshape Paper 1 before any hardware investment.

### Three numbers to pull before committing to hardware

1. **Exact sensor + vertical line count / angular resolution at the shelf working depth
   (~1–1.5 m).** Determines where on the Result-1 curve the robot sits.
2. **Scan pattern: repetitive vs non-repetitive.** Determines which row of the decision
   table applies (Result 2).
3. **Per-visibility-update integration window.** A short window keeps even a
   non-repetitive sensor effectively sparse per fused frame (gait helps); a long window
   lets it self-densify (gait redundant). This is the swing variable for a Livox unit.

Plug those three numbers into this harness — `gait_visibility.sparse_lidar` already
accepts arbitrary per-scan elevation patterns, so the real beam table and integration
window can be modeled directly — and re-run `run_sparsity_study.py` with them.

### Decision recommendation

- **If the Go2 carries a sparse fixed-line LiDAR** → proceed to the Isaac/hardware runs
  with the angular framing intact; expect a +0.15–0.25 deep/hidden advantage.
- **If it carries a non-repetitive Livox** → run step 3 first. If the margin stays ~0
  under the real integration window, reframe Paper 1 around *opportunistic, zero-hardware
  multi-view (vertical + lateral)* — still novel for legged retail — and move the
  active-angular emphasis to Paper 3 (commanded posture / information-gain MPC), where
  *deliberately* commanded pitch, not incidental gait pitch, is the contribution.

## Caveats

The sparse model uses idealized beams at fixed azimuth resolution and treats
non-repetitive scanning as per-scan elevation jitter — a reasonable proxy, but the real
Mid-360 pattern and its time-accumulation behaviour should be modeled directly (the code
supports it) before a final call. The targets here are a controlled three-height stack;
absolute margins will shift with real shelf statistics, but the *ordering* (dense→0,
sparse-fixed→large, non-repetitive→small) is the robust, decision-relevant finding.

## Verdict table

| check | result |
|---|---|
| Pitch fills inter-beam gaps as beams sparsen | **YES** (margin 0 → +0.24, deep) |
| Advantage exists at wide FOV if beams are sparse | **YES** (≤16 lines) |
| Advantage survives a non-repetitive scanner | **no** (+0.205 → +0.025) |
| Go/no-go depends on the real Go2 sensor + window | **YES — pull the 3 numbers above** |

---
*Reproduce:* `python experiments/run_sparsity_study.py`
(writes `results/sparsity_study_results.json` + `results/figures/sparsity_study.png`).
New sensor model + test: `gait_visibility/sparse_lidar.py`, `tests/test_sparse_lidar.py`.
