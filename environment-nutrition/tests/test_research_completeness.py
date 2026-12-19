"""
tests/test_research_completeness.py

Unit tests for the pure research-export completeness summariser used by the
Streamlit data-completeness view (PP2 §7.8). No database or backend required.
"""

from research.research_completeness import summarize_completeness


def _records():
    """A small fixture mixing JSON-style (camelCase) and CSV-style (snake_case)
    export rows for two pseudonymous participants."""
    return [
        # P-a: 2 sessions; one has RPE, indoor reading + matched outdoor snapshot.
        {"participantId": "P-a", "schemaVersion": "1.0.0", "kind": "environment",
         "sessionId": "s1", "payload": {"facilityType": "INDOOR_AC"}, "missing": []},
        {"participantId": "P-a", "schemaVersion": "1.0.0", "kind": "outdoor_weather_snapshot",
         "sessionId": "s1", "payload": {}, "missing": ["pm2_5"]},
        {"participantId": "P-a", "schemaVersion": "1.0.0", "kind": "session_rpe",
         "sessionId": "s1", "payload": {"actualSessionRpe": 7}},
        # s2 has an indoor reading but NO outdoor snapshot and NO rpe.
        {"participantId": "P-a", "schemaVersion": "1.0.0", "kind": "environment",
         "sessionId": "s2", "payload": {"facilityType": "INDOOR_NON_AC"},
         "qualityFlags": ["STALE_READING"]},
        # P-b (CSV-style keys): 1 session, rpe done, outdoor-only (no indoor), so NOT matched.
        {"participant_id": "P-b", "schema_version": "1.0.0", "kind": "session_rpe",
         "session_id": "sb", "payload_json": "{\"actualSessionRpe\": 5}"},
        {"participant_id": "P-b", "schema_version": "1.0.0", "kind": "outdoor_weather_snapshot",
         "session_id": "sb", "missing_values": "humidity_pct|pm2_5", "quality_flags": ""},
    ]


def test_per_participant_and_overall_counts():
    summary = summarize_completeness(_records())
    totals = summary["totals"]
    assert totals["participants"] == 2
    assert totals["sessions"] == 3  # P-a: s1,s2 ; P-b: sb
    assert totals["indoor_measurements"] == 2  # both P-a environment readings are indoor
    assert totals["matched_weather_snapshots"] == 1  # only P-a/s1 has indoor + outdoor

    by_id = {p["participant_id"]: p for p in summary["participants"]}
    assert by_id["P-a"]["sessions"] == 2
    assert by_id["P-a"]["rpe_completed"] == 1
    assert by_id["P-a"]["rpe_completion_pct"] == 50.0
    assert by_id["P-a"]["matched_weather_snapshots"] == 1
    assert by_id["P-b"]["rpe_completion_pct"] == 100.0
    assert by_id["P-b"]["matched_weather_snapshots"] == 0


def test_missing_and_quality_are_distinct_and_aggregated():
    summary = summarize_completeness(_records())
    # missing fields aggregated across JSON list + CSV '|'-joined string
    assert summary["missing_fields"]["pm2_5"] == 2
    assert summary["missing_fields"]["humidity_pct"] == 1
    # quality flags are tracked separately from missing fields
    assert summary["quality_flags"]["STALE_READING"] == 1
    assert "STALE_READING" not in summary["missing_fields"]
    assert summary["schema_versions"] == ["1.0.0"]


def test_empty_export_does_not_divide_by_zero():
    summary = summarize_completeness([])
    assert summary["totals"]["participants"] == 0
    # completion is undefined (None), never a misleading 0% or a crash
    assert summary["totals"]["rpe_completion_pct"] is None
    assert summary["participants"] == []
