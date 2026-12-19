"""Synthetic-fixture tests for the Phase-4 Bland-Altman agreement analysis (RQ1).

These fixtures are illustrative only and are NOT research findings.
"""

import math

from ml.bland_altman import bland_altman


def test_bias_and_loa_on_simple_fixture():
    # Indoor consistently cooler than outdoor by ~2C in AC gyms.
    rows = [
        {"gym_id": "g1", "facility_type": "INDOOR_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": 24.0, "outdoor_temp_c": 26.0},
        {"gym_id": "g1", "facility_type": "INDOOR_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": 23.0, "outdoor_temp_c": 26.0},
        {"gym_id": "g2", "facility_type": "INDOOR_NON_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": 31.0, "outdoor_temp_c": 30.0},
        {"gym_id": "g2", "facility_type": "INDOOR_NON_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": 32.0, "outdoor_temp_c": 30.0},
    ]
    res = bland_altman(rows)
    assert res["measured_pairs"] == 4
    # overall bias = mean([-2,-3,1,2]) = -0.5
    assert math.isclose(res["overall"]["pooled"]["bias"], -0.5, abs_tol=1e-9)
    # AC gyms are cooler indoors -> negative bias; non-AC warmer indoors -> positive.
    assert res["by_facility"]["INDOOR_AC"]["pooled"]["bias"] < 0
    assert res["by_facility"]["INDOOR_NON_AC"]["pooled"]["bias"] > 0
    # LoA brackets the bias
    ac = res["by_facility"]["INDOOR_AC"]["pooled"]
    assert ac["loa_lower"] <= ac["bias"] <= ac["loa_upper"]


def test_estimated_readings_are_excluded_not_mixed_in():
    rows = [
        {"gym_id": "g1", "facility_type": "INDOOR_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": 24.0, "outdoor_temp_c": 26.0},
        {"gym_id": "g1", "facility_type": "INDOOR_AC", "reading_method": "AC_DISPLAY",
         "indoor_temp_c": 18.0, "outdoor_temp_c": 26.0},  # must be excluded
        {"gym_id": "g2", "facility_type": "INDOOR_AC", "reading_method": "THERMOMETER",
         "indoor_temp_c": None, "outdoor_temp_c": 26.0},  # incomplete -> skipped, not zero
    ]
    res = bland_altman(rows)
    assert res["measured_pairs"] == 1
    assert res["excluded_estimated_readings"] == 1
    assert res["skipped_incomplete_pairs"] == 1


def test_repeated_measures_correction_runs_with_multiple_gyms():
    rows = []
    for gi, base in enumerate([25.0, 28.0, 31.0]):
        for k in range(4):
            rows.append({
                "gym_id": f"g{gi}", "facility_type": "INDOOR_AC", "reading_method": "SENSOR",
                "indoor_temp_c": base - 2.0 + 0.1 * k, "outdoor_temp_c": base,
            })
    res = bland_altman(rows)
    rm = res["overall"]["repeated_measures"]
    assert rm["method"] == "repeated_measures_1999"
    assert rm["n_groups"] == 3
    assert rm["loa_lower"] < rm["bias"] < rm["loa_upper"]
