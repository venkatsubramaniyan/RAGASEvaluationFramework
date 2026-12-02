import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path

from utils.config_loader import resolve_path


@dataclass(frozen=True)
class ScoringArtifacts:
    manifest: dict
    summary: dict | None
    summary_status: str
    records: list[dict]
    results_status: str
    telemetry: dict | None
    telemetry_status: str


def _read_json(path: Path) -> tuple[dict | None, str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None, "invalid"
    if not isinstance(value, dict):
        return None, "invalid"
    return value, "available"


def read_scoring_artifacts(run_id: str, results_directory: str | Path) -> ScoringArtifacts:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid scoring run ID")
    root = resolve_path(results_directory)
    manifest, manifest_status = _read_json(root / f"{run_id}.manifest.json")
    if manifest_status != "available" or manifest is None:
        raise ValueError("Scoring run manifest is missing or malformed")
    if manifest.get("run_id") != run_id or manifest.get("pipeline") != "evaluation_scoring":
        raise ValueError("Scoring run manifest identity is incompatible")

    summary, summary_status = _read_json(root / f"{run_id}_summary.json")
    if summary is not None and summary.get("run_id") != run_id:
        raise ValueError("Scoring summary identity is incompatible")

    telemetry, telemetry_status = _read_json(
        root / f"{run_id}.telemetry.summary.json"
    )
    if telemetry is not None and (
        telemetry.get("run_id") != run_id
        or telemetry.get("pipeline") != "evaluation_scoring"
    ):
        telemetry = None
        telemetry_status = "incompatible"

    path = root / f"{run_id}.jsonl"
    records = []
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return ScoringArtifacts(
            manifest, summary, summary_status, records, "missing",
            telemetry, telemetry_status,
        )
    except OSError:
        return ScoringArtifacts(
            manifest, summary, summary_status, records, "unreadable",
            telemetry, telemetry_status,
        )

    complete = True
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeError, ValueError):
            complete = False
            continue
        if not isinstance(record, dict):
            complete = False
            continue
        records.append(record)

    return ScoringArtifacts(
        manifest, summary, summary_status, records,
        "available" if complete else "malformed",
        telemetry, telemetry_status,
    )


def safe_telemetry_totals(value: object, fields: tuple[str, ...]) -> dict | None:
    if not isinstance(value, dict):
        return None
    safe = {}
    boolean_fields = {
        "usage_complete", "cached_input_complete",
        "reasoning_complete", "cost_complete",
    }
    cost_fields = {"known_cost_usd", "cost_usd"}
    duration_fields = {
        "http_duration_seconds", "rate_limiter_wait_seconds",
    }
    for field in fields:
        if field not in value:
            continue
        item = value[field]
        if field in boolean_fields:
            safe[field] = item if isinstance(item, bool) else None
        elif field in cost_fields:
            if item is None:
                safe[field] = None
            else:
                try:
                    amount = Decimal(item)
                except (InvalidOperation, TypeError, ValueError):
                    safe[field] = None
                else:
                    safe[field] = (
                        str(amount) if amount.is_finite() and amount >= 0 else None
                    )
        elif field in duration_fields:
            safe[field] = (
                item if isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
                and item >= 0
                else None
            )
        elif item is None or (
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
        ):
            safe[field] = item
        else:
            safe[field] = None
    return safe
