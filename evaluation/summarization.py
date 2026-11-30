"""Evaluate generated meeting summaries against human-verified references."""
import argparse
import time
from pathlib import Path

from evaluation.common import bounded_api_call, load_jsonl, require_verified_reference, write_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/summarization_template.jsonl")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--request-delay", type=float, default=1.0)
    args = parser.parse_args()

    from rouge_score import rouge_scorer
    from core.summarize import summarize

    data_path = Path(args.dataset)
    samples = load_jsonl(data_path)
    if not samples:
        raise SystemExit("Dataset has no records.")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rows = []
    for sample in samples:
        require_verified_reference(sample, str(data_path))
        transcript, reference = sample.get("transcript", ""), sample.get("reference_summary", "")
        if not transcript.strip() or not reference.strip():
            raise ValueError(f"{sample.get('id')}: transcript and reference_summary are required.")
        started = time.perf_counter()
        generated = bounded_api_call(lambda: summarize(transcript), max_retries=args.max_retries)
        latency = time.perf_counter() - started
        scores = scorer.score(reference, generated)
        rows.append({
            "id": sample.get("id", ""),
            "rouge1_f1": scores["rouge1"].fmeasure,
            "rougeL_f1": scores["rougeL"].fmeasure,
            "summarization_latency_sec": round(latency, 4),
            "reference_summary": reference,
            "generated_summary": generated,
        })
        if args.request_delay:
            time.sleep(max(0, args.request_delay))
    metrics = {
        "rouge1_f1_mean": sum(row["rouge1_f1"] for row in rows) / len(rows),
        "rougeL_f1_mean": sum(row["rougeL_f1"] for row in rows) / len(rows),
        "summarization_latency_sec_mean": sum(row["summarization_latency_sec"] for row in rows) / len(rows),
        "factual_faithfulness": "pending manual claim review",
        "n": len(rows),
    }
    result_path = write_result(
        "summarization", rows, metrics, args.output_dir,
        review_fields=("supported_claims", "total_claims", "review_notes"),
    )
    print(f"Saved evaluation: {result_path}; factual faithfulness needs manual review.")


if __name__ == "__main__":
    main()
