"""Evaluate meeting action-item and decision extraction against verified labels."""
import argparse
import time
from pathlib import Path

from evaluation.common import bounded_api_call, load_jsonl, require_verified_reference, set_prf, split_generated_items, write_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/extraction_template.jsonl")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--request-delay", type=float, default=1.0)
    args = parser.parse_args()

    from core.extractor import extract_action_items, extract_key_decisions

    data_path = Path(args.dataset)
    samples = load_jsonl(data_path)
    if not samples:
        raise SystemExit("Dataset has no records.")
    rows = []
    for sample in samples:
        require_verified_reference(sample, str(data_path))
        transcript = sample.get("transcript", "")
        gold_actions = sample.get("reference_action_items")
        gold_decisions = sample.get("reference_decisions")
        if not transcript.strip() or not isinstance(gold_actions, list) or not isinstance(gold_decisions, list):
            raise ValueError(f"{sample.get('id')}: transcript and both reference lists are required.")
        started = time.perf_counter()
        action_text = bounded_api_call(lambda: extract_action_items(transcript), max_retries=args.max_retries)
        decision_text = bounded_api_call(lambda: extract_key_decisions(transcript), max_retries=args.max_retries)
        latency = time.perf_counter() - started
        pred_actions = split_generated_items(action_text)
        pred_decisions = split_generated_items(decision_text)
        action_p, action_r, action_f = set_prf(pred_actions, gold_actions)
        decision_p, decision_r, decision_f = set_prf(pred_decisions, gold_decisions)
        rows.append({
            "id": sample.get("id", ""),
            "action_precision": action_p, "action_recall": action_r, "action_f1": action_f,
            "decision_precision": decision_p, "decision_recall": decision_r, "decision_f1": decision_f,
            "extraction_latency_sec": round(latency, 4),
            "reference_action_items": gold_actions, "predicted_action_items": pred_actions,
            "reference_decisions": gold_decisions, "predicted_decisions": pred_decisions,
        })
        if args.request_delay:
            time.sleep(max(0, args.request_delay))
    fields = ("action_precision", "action_recall", "action_f1", "decision_precision", "decision_recall", "decision_f1", "extraction_latency_sec")
    metrics = {f"{field}_mean": sum(row[field] for row in rows) / len(rows) for field in fields}
    metrics["n"] = len(rows)
    result_path = write_result("extraction", rows, metrics, args.output_dir)
    print(f"Saved verified-reference evaluation: {result_path}")


if __name__ == "__main__":
    main()
