"""Shared dataset, retry, and artifact helpers for evaluation scripts."""
from __future__ import annotations

import csv
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Each JSONL row must be an object ({path}, line {line_number}).")
            rows.append(row)
    return rows


def require_verified_reference(row: dict, dataset: str) -> None:
    if row.get("reference_verified") is not True:
        raise ValueError(
            f"Dataset {dataset!r}, item {row.get('id', '<unknown>')!r} has no manually verified reference."
        )


def resolve_path(dataset_path: str | Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = Path(dataset_path).resolve().parent / candidate
    return candidate.resolve()


def bounded_api_call(call, *, max_retries: int = 1, min_delay: float = 1.0):
    """Retry only recognizable rate-limit rejections, with a small bounded backoff."""
    for attempt in range(max_retries + 1):
        try:
            return call()
        except Exception as exc:
            message = str(exc).lower()
            limited = any(s in message for s in ("429", "rate limit", "rate_limit", "too many requests", "resource_exhausted"))
            if not limited or attempt >= max_retries:
                raise
            time.sleep(min_delay * (2 ** attempt))


def result_paths(component: str, output_dir: str | Path) -> tuple[str, Path, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{component}_{run_id}"
    return run_id, output_dir / f"{stem}.json", output_dir / f"{stem}.csv"


def write_result(
    component: str,
    rows: list[dict],
    metrics: dict,
    output_dir: str | Path = "evaluation/results",
    *,
    review_fields: tuple[str, ...] = (),
) -> Path:
    run_id, json_path, csv_path = result_paths(component, output_dir)
    completed_rows = [{"run_id": run_id, **row} for row in rows]
    result = {
        "component": component,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "rows": completed_rows,
        "manual_review_required": list(review_fields),
    }
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    columns = sorted({key for row in completed_rows for key in row})
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in completed_rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })

    if review_fields:
        review_path = Path(output_dir) / f"{component}_{run_id}_manual_review.csv"
        fields = ["run_id", "id", *review_fields, "reviewer", "reviewed_at"]
        if any("configuration" in row for row in completed_rows):
            fields.insert(2, "configuration")
        with review_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for row in completed_rows:
                review_row = {"run_id": run_id, "id": row.get("id", "")}
                if "configuration" in fields:
                    review_row["configuration"] = row.get("configuration", "")
                writer.writerow(review_row)

    from evaluation.report import refresh_report

    refresh_report(output_dir)
    return json_path


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", str(value or "").casefold(), flags=re.UNICODE))


def token_f1(prediction: str, reference: str) -> tuple[float, float, float]:
    pred = normalize_text(prediction).split()
    ref = normalize_text(reference).split()
    if not pred and not ref:
        return 1.0, 1.0, 1.0
    if not pred or not ref:
        return 0.0, 0.0, 0.0
    from collections import Counter

    overlap = sum((Counter(pred) & Counter(ref)).values())
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def split_generated_items(text: str) -> list[str]:
    items = []
    for line in str(text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if line and not re.match(r"^no\s+(?:action items|key decisions)\s+found\.?$", line, re.I):
            items.append(line)
    return items


def set_prf(predicted: list[str], expected: list[str]) -> tuple[float, float, float]:
    """Strict normalized exact-item Precision/Recall/F1; refs must be human verified."""
    pred = [normalize_text(item) for item in predicted if normalize_text(item)]
    gold = [normalize_text(item) for item in expected if normalize_text(item)]
    matched = 0
    remaining = list(gold)
    for item in pred:
        if item in remaining:
            remaining.remove(item)
            matched += 1
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    precision = matched / len(pred) if pred else 0.0
    recall = matched / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
