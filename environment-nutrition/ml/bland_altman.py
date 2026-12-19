"""
ml/bland_altman.py  (Phase 4 — offline research analysis, RQ1)

Bland-Altman agreement between time-matched MEASURED INDOOR gym readings and the
OUTDOOR OpenWeather estimate, reported separately for AC vs non-AC gyms.

Method
------
Pooled agreement (single reading per gym): bias = mean(indoor - outdoor);
limits of agreement (LoA) = bias ± 1.96 · SD(differences).

Repeated readings per gym: the pooled SD understates/overstates the true spread
because readings within one gym are correlated. We correct the variance with the
one-way (random-effects) decomposition of Bland & Altman (1999, "Measuring
agreement in method comparison studies", Stat Methods Med Res 8:135-160):

    var(difference) = MSW + (MSB − MSW) / n0

where MSW/MSB are the within/between-gym mean squares of the differences and n0 is
the size-correction for unequal cluster sizes. LoA = bias ± 1.96 · sqrt(var).

Important limitations (do NOT overstate):
  * Agreement is not accuracy: a small bias with wide LoA still means outdoor data
    is an unreliable stand-in for an individual indoor session.
  * ESTIMATED readings (AC-display / eyeballed) are excluded from the measured
    reference analysis and summarised separately — never mixed in as measured data.

No real data exists yet; this module is driven by whatever rows are passed in and is
covered by synthetic fixtures only (tests/test_bland_altman.py).
Student ID: IT23166660
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

Z_95 = 1.959963984540054  # 1.96, two-sided 95%


def _pooled_loa(diffs: np.ndarray) -> Dict[str, float]:
    n = int(diffs.size)
    bias = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else float("nan")
    return {
        "n": n,
        "bias": bias,
        "sd_diff": sd,
        "loa_lower": bias - Z_95 * sd if n > 1 else float("nan"),
        "loa_upper": bias + Z_95 * sd if n > 1 else float("nan"),
        "method": "pooled",
    }


def _repeated_measures_loa(diffs: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """LoA with the Bland-Altman (1999) one-way correction for multiple readings per gym."""
    uniq = np.unique(groups)
    m = int(uniq.size)
    N = int(diffs.size)
    bias = float(diffs.mean())
    if m < 2 or N <= m:
        # Not enough structure for the correction; fall back to the pooled estimate.
        out = _pooled_loa(diffs)
        out["method"] = "pooled_fallback"
        out["n_groups"] = m
        return out

    grand = diffs.mean()
    ss_within = 0.0
    ss_between = 0.0
    sum_ni_sq = 0.0
    for g in uniq:
        d = diffs[groups == g]
        ni = d.size
        sum_ni_sq += ni * ni
        ss_within += float(((d - d.mean()) ** 2).sum())
        ss_between += ni * float((d.mean() - grand) ** 2)

    msw = ss_within / (N - m)
    msb = ss_between / (m - 1)
    n0 = (N - sum_ni_sq / N) / (m - 1)
    var_diff = msw + (msb - msw) / n0 if n0 > 0 else msw
    var_diff = max(var_diff, 0.0)
    sd = float(np.sqrt(var_diff))
    return {
        "n": N,
        "n_groups": m,
        "bias": bias,
        "sd_diff": sd,
        "loa_lower": bias - Z_95 * sd,
        "loa_upper": bias + Z_95 * sd,
        "method": "repeated_measures_1999",
    }


def bland_altman(
    rows: List[Dict[str, Any]],
    measured_key: str = "indoor_temp_c",
    reference_key: str = "outdoor_temp_c",
    gym_key: str = "gym_id",
    facility_key: str = "facility_type",
    reading_method_key: str = "reading_method",
    estimated_methods: Optional[set] = None,
) -> Dict[str, Any]:
    """Compute Bland-Altman agreement overall and split by facility type.

    Rows with an estimated reading method (default: AC_DISPLAY, ESTIMATE) are
    excluded from the measured analysis and counted separately. Rows missing either
    value are skipped (missing is never coerced to zero).
    """
    estimated_methods = estimated_methods or {"AC_DISPLAY", "ESTIMATE", "ESTIMATED"}

    measured_rows: List[Dict[str, Any]] = []
    excluded_estimated = 0
    skipped_incomplete = 0
    for r in rows:
        meas = r.get(measured_key)
        ref = r.get(reference_key)
        if meas is None or ref is None:
            skipped_incomplete += 1
            continue
        if str(r.get(reading_method_key, "")).upper() in estimated_methods:
            excluded_estimated += 1
            continue
        measured_rows.append(r)

    def _summary(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"n": 0}
        diffs = np.array([float(r[measured_key]) - float(r[reference_key]) for r in subset])
        groups = np.array([r.get(gym_key, "NA") for r in subset], dtype=object)
        pooled = _pooled_loa(diffs)
        repeated = _repeated_measures_loa(diffs, groups)
        return {"pooled": pooled, "repeated_measures": repeated}

    by_facility: Dict[str, Any] = {}
    facilities = sorted({str(r.get(facility_key, "UNKNOWN")) for r in measured_rows})
    for fac in facilities:
        by_facility[fac] = _summary([r for r in measured_rows if str(r.get(facility_key, "UNKNOWN")) == fac])

    return {
        "overall": _summary(measured_rows),
        "by_facility": by_facility,
        "excluded_estimated_readings": excluded_estimated,
        "skipped_incomplete_pairs": skipped_incomplete,
        "measured_pairs": len(measured_rows),
        "note": (
            "Agreement is not accuracy. Estimated (AC-display/eyeballed) readings are "
            "excluded from the measured reference and counted separately. No real data yet."
        ),
    }
