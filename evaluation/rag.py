"""Sweep RAG chunk/retriever settings and score against human-verified evidence."""
import argparse
import itertools
import time
import uuid
from pathlib import Path

from evaluation.common import bounded_api_call, load_jsonl, require_verified_reference, write_result
from evaluation.metrics import answer_correctness_proxy, evidence_metrics, is_abstention


def parse_values(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or any(number <= 0 for number in values):
        raise argparse.ArgumentTypeError("Provide one or more positive comma-separated integers.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/rag_template.jsonl")
    parser.add_argument("--chunk-sizes", type=parse_values, default=parse_values("700,1000,1400"))
    parser.add_argument("--chunk-overlaps", type=parse_values, default=parse_values("100,180,250"))
    parser.add_argument("--top-ks", type=parse_values, default=parse_values("4,8,12"))
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument("--max-configurations", type=int, default=0, help="Optional cap; 0 evaluates the full grid.")
    args = parser.parse_args()

    from core.rag_engine import build_rag_chain

    data_path = Path(args.dataset)
    samples = load_jsonl(data_path)
    if not samples:
        raise SystemExit("Dataset has no records.")
    for sample in samples:
        require_verified_reference(sample, str(data_path))
        if not sample.get("transcript", "").strip() or not sample.get("question", "").strip():
            raise ValueError(f"{sample.get('id')}: transcript and question are required.")
        if not isinstance(sample.get("answerable"), bool):
            raise ValueError(f"{sample.get('id')}: answerable must be a manually reviewed boolean.")

    configurations = list(itertools.product(args.chunk_sizes, args.chunk_overlaps, args.top_ks))
    invalid = [(size, overlap) for size, overlap, _ in configurations if overlap >= size]
    if invalid:
        raise ValueError(f"chunk overlap must be smaller than chunk size; invalid pairs: {invalid}")
    if args.max_configurations:
        configurations = configurations[:args.max_configurations]
    rows = []
    config_metrics = {}
    for chunk_size, overlap, top_k in configurations:
        config_key = f"chunk={chunk_size},overlap={overlap},top_k={top_k}"
        config_id = uuid.uuid4().hex[:10]
        for sample in samples:
            context_observations = []
            chain = build_rag_chain(
                sample["transcript"],
                session_id=f"eval_{config_id}_{str(sample.get('id', 'item'))[:12]}",
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                top_k=top_k,
                force_retrieval=True,
                context_callback=lambda context, latency: context_observations.append((context, latency)),
            )
            started = time.perf_counter()
            answer = bounded_api_call(
                lambda: chain.invoke(sample["question"]), max_retries=args.max_retries
            )
            response_latency = time.perf_counter() - started
            context, retrieval_latency = context_observations[-1] if context_observations else ("", 0.0)
            context_precision, context_recall, evidence_hits = evidence_metrics(
                context, sample.get("evidence", [])
            )
            if sample["answerable"]:
                correctness_precision, correctness_recall, correctness_f1 = answer_correctness_proxy(
                    answer, sample.get("reference_answer", "")
                )
            else:
                correctness_precision = correctness_recall = correctness_f1 = None
            abstained = is_abstention(answer)
            rows.append({
                "id": sample.get("id", ""),
                "question_type": sample.get("question_type", ""),
                "configuration": config_key,
                "chunk_size": chunk_size,
                "chunk_overlap": overlap,
                "top_k": top_k,
                "answerable": sample["answerable"],
                "context_precision_evidence_proxy": context_precision,
                "context_recall_evidence_proxy": context_recall,
                "answer_correctness_token_f1_proxy": correctness_f1,
                "correct_abstention": abstained if not sample["answerable"] else None,
                "unanswerable_hallucination_flag": (not abstained) if not sample["answerable"] else None,
                "retrieval_latency_sec": round(retrieval_latency, 5),
                "chatbot_response_latency_sec": round(response_latency, 4),
                "reference_answer": sample.get("reference_answer", ""),
                "evidence": sample.get("evidence", []),
                "retrieved_context": context,
                "evidence_hits": evidence_hits,
                "answer": answer,
                "answer_relevancy_manual": "",
                "faithfulness_claims_manual": "",
            })
            if args.request_delay:
                time.sleep(max(0, args.request_delay))

        config_rows = [row for row in rows if row["configuration"] == config_key]
        for metric in (
            "context_precision_evidence_proxy", "context_recall_evidence_proxy",
            "answer_correctness_token_f1_proxy", "retrieval_latency_sec",
            "chatbot_response_latency_sec",
        ):
            values = [row[metric] for row in config_rows if isinstance(row[metric], (int, float))]
            config_metrics.setdefault(config_key, {})[f"{metric}_mean"] = (
                sum(values) / len(values) if values else None
            )
        unanswerable = [row for row in config_rows if row["answerable"] is False]
        abstentions = [row["correct_abstention"] for row in unanswerable]
        config_metrics[config_key]["correct_abstention_rate"] = (
            sum(abstentions) / len(abstentions) if abstentions else None
        )

    result_path = write_result(
        "rag", rows, config_metrics, args.output_dir,
        review_fields=(
            "answer_relevant_0_or_1", "faithfulness_supported_claims",
            "faithfulness_total_claims", "unanswerable_hallucination_0_or_1",
            "correct_abstention_0_or_1", "review_notes",
        ),
    )
    print(f"Saved RAG sweep: {result_path}")
    print("Answer relevancy and faithfulness are pending human review; inspect the matching manual-review CSV.")


if __name__ == "__main__":
    main()
