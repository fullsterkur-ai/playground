"""
app/services/research_completeness.py

Pure, dependency-free summariser for the C4 research export (the frozen
ResearchRecord schema served by the BFF /research/export endpoint, in JSON or
CSV-derived dict form). It powers the lightweight data-completeness view in the
Streamlit dashboard (PP2 §7.8) and is kept pure so it can be unit-tested without
a database or a running backend.

It reports, per pseudonymous participant and overall:
  - number of distinct sessions,
  - Session RPE completion (sessions with a recorded actual RPE),
  - indoor/measured environment readings,
  - matched outdoor weather snapshots (sessions holding BOTH an indoor reading
    and a time-matched outdoor snapshot, per §7.1),
  - aggregated missing fields and data-quality flags.

Zero, null and missing are treated distinctly: absent values never silently
count as zero, and records are read defensively so partial exports do not crash.
Student ID: IT23166660
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# facilityType values that count as an indoor (gym microclimate) reading.
INDOOR_FACILITY_TYPES = {"INDOOR_AC", "INDOOR_NON_AC"}


def _get(record: Dict[str, Any], *keys: str) -> Any:
    """First present, non-None value among keys (supports camelCase JSON and
    snake_case CSV exports)."""
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _as_list(value: Any) -> List[str]:
    """Normalise a missing/quality field to a list of strings.

    Accepts a real list (JSON) or a '|'-joined string (CSV cell)."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v is not None and str(v) != ""]
    text = str(value).strip()
    if not text:
        return []
    return [part for part in text.split("|") if part]


def _as_dict(value: Any) -> Dict[str, Any]:
    """payload/units may arrive as a dict (JSON) or a JSON string (CSV)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        import json

        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def _is_indoor_environment(record: Dict[str, Any]) -> bool:
    payload = _as_dict(_get(record, "payload", "payload_json"))
    facility = payload.get("facilityType") or payload.get("facility_type")
    return str(facility).upper() in INDOOR_FACILITY_TYPES if facility else False


def _pct(part: int, whole: int) -> Optional[float]:
    """Completion percentage, or None when there is nothing to divide by
    (undefined, not zero)."""
    if whole <= 0:
        return None
    return round(100.0 * part / whole, 1)


def summarize_completeness(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarise research-export records into per-participant and overall
    completeness metrics. Input is the list under the export's ``records`` key."""
    per_participant: Dict[str, Dict[str, Any]] = {}
    schema_versions: set = set()
    missing_fields: Dict[str, int] = {}
    quality_flags: Dict[str, int] = {}

    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        pid = _get(rec, "participantId", "participant_id") or "UNKNOWN"
        kind = _get(rec, "kind") or ""
        session_id = _get(rec, "sessionId", "session_id")
        schema_version = _get(rec, "schemaVersion", "schema_version")
        if schema_version is not None:
            schema_versions.add(str(schema_version))

        bucket = per_participant.setdefault(
            pid,
            {
                "participant_id": pid,
                "records": 0,
                "_sessions": set(),
                "_rpe_sessions": set(),
                "indoor_measurements": 0,
                "_indoor_sessions": set(),
                "_outdoor_sessions": set(),
            },
        )
        bucket["records"] += 1
        if session_id:
            bucket["_sessions"].add(session_id)

        if kind == "session_rpe" and session_id:
            bucket["_rpe_sessions"].add(session_id)
        elif kind == "environment" and _is_indoor_environment(rec):
            bucket["indoor_measurements"] += 1
            if session_id:
                bucket["_indoor_sessions"].add(session_id)
        elif kind == "outdoor_weather_snapshot" and session_id:
            bucket["_outdoor_sessions"].add(session_id)

        for field in _as_list(_get(rec, "missing", "missing_values")):
            missing_fields[field] = missing_fields.get(field, 0) + 1
        for flag in _as_list(_get(rec, "qualityFlags", "quality_flags")):
            quality_flags[flag] = quality_flags.get(flag, 0) + 1

    participants: List[Dict[str, Any]] = []
    total_sessions = 0
    total_rpe = 0
    total_indoor = 0
    total_matched = 0
    for pid, b in sorted(per_participant.items()):
        sessions = len(b["_sessions"])
        rpe_done = len(b["_rpe_sessions"] & b["_sessions"]) if b["_sessions"] else len(b["_rpe_sessions"])
        matched = len(b["_indoor_sessions"] & b["_outdoor_sessions"])
        total_sessions += sessions
        total_rpe += rpe_done
        total_indoor += b["indoor_measurements"]
        total_matched += matched
        participants.append(
            {
                "participant_id": pid,
                "records": b["records"],
                "sessions": sessions,
                "rpe_completed": rpe_done,
                "rpe_completion_pct": _pct(rpe_done, sessions),
                "indoor_measurements": b["indoor_measurements"],
                "matched_weather_snapshots": matched,
            }
        )

    return {
        "schema_versions": sorted(schema_versions),
        "participants": participants,
        "totals": {
            "participants": len(participants),
            "records": sum(p["records"] for p in participants),
            "sessions": total_sessions,
            "rpe_completed": total_rpe,
            "rpe_completion_pct": _pct(total_rpe, total_sessions),
            "indoor_measurements": total_indoor,
            "matched_weather_snapshots": total_matched,
        },
        "missing_fields": dict(sorted(missing_fields.items(), key=lambda kv: (-kv[1], kv[0]))),
        "quality_flags": dict(sorted(quality_flags.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
