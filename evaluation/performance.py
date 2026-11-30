"""Measure transcription, summary, retrieval, chat, and end-to-end latency."""
import argparse
import tempfile
import time
import uuid
from pathlib import Path

from evaluation.common import bounded_api_call, load_jsonl, resolve_path, write_result


def mean(rows, key):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/performance_template.jsonl")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--request-delay", type=float, default=2.0)
    args = parser.parse_args()

    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all
    from core.summarize import summarize
    from core.extractor import extract_action_items, extract_key_decisions
    from core.rag_engine import build_rag_chain

    data_path = Path(args.dataset)
    samples = load_jsonl(data_path)
    if not samples:
        raise SystemExit("Dataset has no records.")
    rows = []
    for sample in samples:
        audio_path = resolve_path(data_path, sample["audio_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(f"{sample.get('id')}: audio file not found: {audio_path}")
        provider = sample.get("provider", "whisper").lower()
        language = "hinglish" if provider == "sarvam" else sample.get("language", "english")
        question = sample.get("question", "What were the main discussion points?")
        e2e_start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="gist-eval-e2e-") as temp_dir:
            chunks = process_input(str(audio_path), output_dir=temp_dir)
            started = time.perf_counter()
            transcript = bounded_api_call(
                lambda: transcribe_all(chunks, language=language),
                max_retries=args.max_retries,
            )
            transcription_latency = time.perf_counter() - started

            started = time.perf_counter()
            summary = bounded_api_call(lambda: summarize(transcript), max_retries=args.max_retries)
            summarization_latency = time.perf_counter() - started

            started = time.perf_counter()
            actions = bounded_api_call(lambda: extract_action_items(transcript), max_retries=args.max_retries)
            decisions = bounded_api_call(lambda: extract_key_decisions(transcript), max_retries=args.max_retries)
            extraction_latency = time.perf_counter() - started

            retrieval_measure = []
            started = time.perf_counter()
            chain = build_rag_chain(
                transcript,
                session_id=f"perf_{uuid.uuid4().hex[:20]}",
                context_callback=lambda _context, elapsed: retrieval_measure.append(elapsed),
            )
            index_setup_latency = time.perf_counter() - started
            started = time.perf_counter()
            answer = bounded_api_call(lambda: chain.invoke(question), max_retries=args.max_retries)
            chatbot_latency = time.perf_counter() - started

        rows.append({
            "id": sample.get("id", ""),
            "provider": provider,
            "language": language,
            "transcription_latency_sec": round(transcription_latency, 4),
            "summarization_latency_sec": round(summarization_latency, 4),
            "extraction_latency_sec": round(extraction_latency, 4),
            "retrieval_latency_sec": round(retrieval_measure[-1], 5) if retrieval_measure else None,
            "rag_index_setup_latency_sec": round(index_setup_latency, 4),
            "chatbot_response_latency_sec": round(chatbot_latency, 4),
            "end_to_end_processing_sec": round(time.perf_counter() - e2e_start, 4),
            "transcript_characters": len(transcript),
            "summary_characters": len(summary),
            "action_items_characters": len(actions),
            "decisions_characters": len(decisions),
            "answer_characters": len(answer),
        })
        if args.request_delay:
            time.sleep(max(0, args.request_delay))
    metric_keys = (
        "transcription_latency_sec", "summarization_latency_sec", "extraction_latency_sec",
        "retrieval_latency_sec", "rag_index_setup_latency_sec", "chatbot_response_latency_sec",
        "end_to_end_processing_sec",
    )
    metrics = {f"{key}_mean": mean(rows, key) for key in metric_keys}
    metrics["n"] = len(rows)
    result_path = write_result("performance", rows, metrics, args.output_dir)
    print(f"Saved performance evaluation: {result_path}")


if __name__ == "__main__":
    main()
