"""Merge manual reviews and create a concise Markdown report from real runs."""
import argparse
import csv
import json
import math
from pathlib import Path


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _merge_manual_review(json_path: Path, result: dict) -> None:
    component, run_id = result.get("component"), result.get("run_id")
    review_path = json_path.parent / f"{component}_{run_id}_manual_review.csv"
    if not review_path.exists():
        return
    with review_path.open(encoding="utf-8-sig", newline="") as source:
        reviews = list(csv.DictReader(source))
    keyed = {
        (row.get("id", ""), row.get("configuration", "")): row
        for row in reviews
    }
    faithfulness_ratios, relevance_scores = [], []
    unanswerable_hallucinations, reviewed_abstentions = [], []
    for row in result.get("rows", []):
        key = (row.get("id", ""), row.get("configuration", ""))
        review = keyed.get(key)
        if not review:
            continue
        for field in (
            "supported_claims", "total_claims", "answer_relevant_0_or_1",
            "faithfulness_supported_claims", "faithfulness_total_claims", "review_notes",
            "unanswerable_hallucination_0_or_1", "correct_abstention_0_or_1",
            "reviewer", "reviewed_at",
        ):
            if review.get(field, "").strip():
                row[field] = review[field]
        supported = _number(
            review.get("supported_claims") or review.get("faithfulness_supported_claims")
        )
        total = _number(
            review.get("total_claims") or review.get("faithfulness_total_claims")
        )
        if supported is not None and total and total > 0 and 0 <= supported <= total:
            faithfulness_ratios.append(supported / total)
        relevance = _number(review.get("answer_relevant_0_or_1"))
        if relevance in (0, 1):
            relevance_scores.append(relevance)
        hallucination = _number(review.get("unanswerable_hallucination_0_or_1"))
        if hallucination in (0, 1):
            unanswerable_hallucinations.append(hallucination)
        abstention = _number(review.get("correct_abstention_0_or_1"))
        if abstention in (0, 1):
            reviewed_abstentions.append(abstention)

    if faithfulness_ratios:
        score = sum(faithfulness_ratios) / len(faithfulness_ratios)
        if component == "summarization":
            result["metrics"]["factual_faithfulness_manual_mean"] = score
            result["metrics"].pop("factual_faithfulness", None)
        else:
            result["metrics"]["faithfulness_manual_mean"] = score
    if relevance_scores:
        result["metrics"]["answer_relevancy_manual_mean"] = sum(relevance_scores) / len(relevance_scores)
    if unanswerable_hallucinations:
        result["metrics"]["unanswerable_hallucination_manual_rate"] = sum(unanswerable_hallucinations) / len(unanswerable_hallucinations)
    if reviewed_abstentions:
        result["metrics"]["correct_abstention_manual_rate"] = sum(reviewed_abstentions) / len(reviewed_abstentions)

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = result.get("rows", [])
    columns = sorted({key for row in rows for key in row})
    csv_path = json_path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def refresh_report(results_dir: str | Path) -> Path:
    results_dir = Path(results_dir)
    report_path = results_dir / "evaluation_report.md"
    result_files = sorted(
        path for path in results_dir.glob("*.json")
        if path.name != "evaluation_report.json"
    ) if results_dir.exists() else []
    loaded = []
    for path in result_files:
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            _merge_manual_review(path, result)
            loaded.append((path, result))
        except (OSError, json.JSONDecodeError, KeyError):
            continue

    lines = ["# Gist Evaluation Report", "", "Generated from recorded evaluation runs. No scores are inferred or filled in.", ""]
    if not loaded:
        lines.extend(["No evaluation runs have been recorded yet.", ""])
    else:
        for path, result in loaded:
            lines.extend([
                f"## {result.get('component', path.stem)} — {result.get('run_id', '')}",
                "",
                f"- Created (UTC): {result.get('created_at_utc', 'unknown')}",
                f"- Evaluated items: {len(result.get('rows', []))}",
            ])
            for key, value in result.get("metrics", {}).items():
                if isinstance(value, dict):
                    lines.append(f"- {key}:")
                    for nested_key, nested_value in value.items():
                        if nested_value is None:
                            lines.append(f"  - {nested_key}: pending manual review or unavailable")
                        elif isinstance(nested_value, (int, float)):
                            lines.append(f"  - {nested_key}: {nested_value:.4f}")
                        else:
                            lines.append(f"  - {nested_key}: {nested_value}")
                elif value is None or isinstance(value, str) and "pending" in value.lower():
                    lines.append(f"- {key}: pending manual review")
                elif isinstance(value, (int, float)):
                    lines.append(f"- {key}: {value:.4f}" if isinstance(value, float) else f"- {key}: {value}")
                elif isinstance(value, str):
                    lines.append(f"- {key}: {value}")
            review_fields = result.get("manual_review_required", [])
            if review_fields:
                lines.append(f"- Manual review file: `{result.get('component')}_{result.get('run_id')}_manual_review.csv`")
            lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="evaluation/results")
    args = parser.parse_args()
    print(f"Wrote {refresh_report(args.results_dir)}")


if __name__ == "__main__":
    main()
