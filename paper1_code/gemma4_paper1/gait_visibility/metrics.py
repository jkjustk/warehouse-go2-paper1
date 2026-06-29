"""The six Milestone-0 metrics (prompt s4), as pure functions over a
VisibilityField plus the scene's (cavity, deep, hidden) ground-truth masks.

Every metric is read-only and side-effect free, so the same call works on a sim
field or on a field accumulated from a real-robot bag.

    1. visibility_coverage      fraction of cavity voxels ever observed
    2. deep_region_coverage     same, restricted to deep voxels (x >= deep_thresh)
    3. occlusion_recovery_gain  coverage(trot) - coverage(static)            [cavity]
    4. hidden_object_recall     fraction of hidden back-row near-face voxels hit
    5. smoothed_control_delta   coverage(trot) - coverage(smoothed)  [the rebuttal #]
    6. phase_wise_marginal_gain marginal voxels each gait-phase bin contributes
                                (leave-one-out + greedy), tying coverage to gait

`compute_all` bundles them for run_milestone0.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .visibility import VisibilityField


# --- 1 & 2 ------------------------------------------------------------------
def visibility_coverage(vf: VisibilityField, cavity_mask: np.ndarray) -> float:
    """Fraction of shelf-cavity voxels ever observed."""
    return vf.coverage(cavity_mask)


def deep_region_coverage(vf: VisibilityField, deep_mask: np.ndarray) -> float:
    """Coverage restricted to deep cavity voxels (the hard region)."""
    return vf.coverage(deep_mask)


# --- 3 ----------------------------------------------------------------------
def occlusion_recovery_gain(vf_trot: VisibilityField, vf_static: VisibilityField,
                            cavity_mask: np.ndarray) -> float:
    """coverage(trot) - coverage(static) over the cavity. Positive => motion helps."""
    return visibility_coverage(vf_trot, cavity_mask) - \
        visibility_coverage(vf_static, cavity_mask)


# --- 4 ----------------------------------------------------------------------
def hidden_object_recall(vf: VisibilityField, hidden_mask: np.ndarray) -> float:
    """Fraction of hidden back-row near-face voxels that were observed."""
    return vf.coverage(hidden_mask)


# --- 5 ----------------------------------------------------------------------
def smoothed_control_delta(vf_trot: VisibilityField, vf_smoothed: VisibilityField,
                           region_mask: np.ndarray) -> float:
    """coverage(trot) - coverage(smoothed), frame count & lateral pass held equal.

    This is the decisive number for the "why not a $150 linear slide" reviewer trap:
    it isolates the contribution of the high-frequency angular gait oscillation that
    the smoothed control removes.
    """
    return vf_trot.coverage(region_mask) - vf_smoothed.coverage(region_mask)


# --- 6 ----------------------------------------------------------------------
def phase_wise_marginal_gain(vf: VisibilityField, region_mask: np.ndarray) -> Dict:
    """Marginal observability each gait-phase bin contributes within `region_mask`.

    Two complementary views, both computed over the SAME scans binned by phase:

    leave_one_out[k] : voxels that ONLY bin k observed -- coverage lost if bin k
                       were dropped. Sum of these is the coverage uniquely caused
                       by individual phases.
    greedy[order]    : marginal voxels added as bins are accumulated in the order
                       of largest individual contribution first (a Shapley-flavoured
                       attribution that also exposes redundancy between phases).

    If every phase observed an identical voxel set, all leave-one-out gains are 0 --
    that would be the honest signature of "no pose diversity from gait", and is
    exactly the failure mode prompt s2.3 warns against hiding.
    """
    region = np.asarray(region_mask, bool)
    n_region = int(region.sum())
    bins = vf.active_phase_bins()

    per_bin = {k: (vf.phase_observed(k) & region) for k in bins}
    union = np.zeros(vf.n, dtype=bool)
    for k in bins:
        union |= per_bin[k]
    union_count = int(union.sum())

    # leave-one-out: voxels lost if bin k is removed
    loo = {}
    for k in bins:
        without_k = np.zeros(vf.n, dtype=bool)
        for j in bins:
            if j != k:
                without_k |= per_bin[j]
        lost = int(union_count - int((without_k & region).sum()))
        loo[k] = {
            "unique_voxels": lost,
            "unique_fraction": (lost / n_region) if n_region else float("nan"),
            "bin_voxels": int(per_bin[k].sum()),
            "bin_fraction": (int(per_bin[k].sum()) / n_region) if n_region else float("nan"),
        }

    # greedy accumulation, largest individual contribution first
    order = sorted(bins, key=lambda k: int(per_bin[k].sum()), reverse=True)
    acc = np.zeros(vf.n, dtype=bool)
    prev = 0
    greedy = []
    for k in order:
        acc |= per_bin[k]
        cur = int(acc.sum())
        greedy.append({
            "bin": k,
            "added_voxels": cur - prev,
            "added_fraction": ((cur - prev) / n_region) if n_region else float("nan"),
            "cumulative_fraction": (cur / n_region) if n_region else float("nan"),
        })
        prev = cur

    return {
        "n_region_voxels": n_region,
        "n_active_bins": len(bins),
        "union_fraction": (union_count / n_region) if n_region else float("nan"),
        "leave_one_out": loo,
        "greedy": greedy,
    }


# --- bundle -----------------------------------------------------------------
def compute_all(fields: Dict[str, VisibilityField],
                cavity_mask: np.ndarray, deep_mask: np.ndarray,
                hidden_mask: np.ndarray) -> Dict:
    """Compute the full Milestone-0 metric set.

    fields expects keys: 'static' (A), 'trot' (B), 'smoothed' (C), 'phase' (D).
    'phase' is a field built from the SAME scans as 'trot' but with phase bins
    populated; it is used for the phase-wise attribution.
    """
    A = fields["static"]; B = fields["trot"]; C = fields["smoothed"]; D = fields["phase"]
    out = {
        "coverage": {
            "static": visibility_coverage(A, cavity_mask),
            "trot": visibility_coverage(B, cavity_mask),
            "smoothed": visibility_coverage(C, cavity_mask),
        },
        "deep_coverage": {
            "static": deep_region_coverage(A, deep_mask),
            "trot": deep_region_coverage(B, deep_mask),
            "smoothed": deep_region_coverage(C, deep_mask),
        },
        "hidden_recall": {
            "static": hidden_object_recall(A, hidden_mask),
            "trot": hidden_object_recall(B, hidden_mask),
            "smoothed": hidden_object_recall(C, hidden_mask),
        },
        "occlusion_recovery_gain_cavity": occlusion_recovery_gain(B, A, cavity_mask),
        "occlusion_recovery_gain_deep": occlusion_recovery_gain(B, A, deep_mask),
        "occlusion_recovery_gain_hidden": occlusion_recovery_gain(B, A, hidden_mask),
        "smoothed_control_delta_cavity": smoothed_control_delta(B, C, cavity_mask),
        "smoothed_control_delta_deep": smoothed_control_delta(B, C, deep_mask),
        "smoothed_control_delta_hidden": smoothed_control_delta(B, C, hidden_mask),
        "phase_wise_marginal_gain_cavity": phase_wise_marginal_gain(D, cavity_mask),
        "phase_wise_marginal_gain_deep": phase_wise_marginal_gain(D, deep_mask),
        "phase_wise_marginal_gain_hidden": phase_wise_marginal_gain(D, hidden_mask),
    }
    return out
