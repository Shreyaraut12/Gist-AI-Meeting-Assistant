"""Evaluate local Whisper or Sarvam transcripts against verified references."""
import argparse
import tempfile
import time
from pathlib import Path

from evaluation.common import bounded_api_call, load_jsonl, require_verified_reference, resolve_path, write_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/datasets/transcription_template.jsonl")
    parser.add_argument("--provider", choices=("whisper", "sarvam"), required=True)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--request-delay", type=float, default=1.0)
    args = parser.parse_args()

    from jiwer import cer, wer
    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all

    data_path = Path(args.dataset)
    samples = load_jsonl(data_path)
    if not samples:
        raise SystemExit("Dataset has no records.")
    output = []
    for sample in samples:
        require_verified_reference(sample, str(data_path))
        if not sample.get("reference_transcript"):
            raise ValueError(f"{sample.get('id')}: reference_transcript is required.")
        audio = resolve_path(data_path, sample["audio_path"])
        if not audio.is_file():
            raise FileNotFoundError(f"{sample.get('id')}: audio file not found: {audio}")
        with tempfile.TemporaryDirectory(prefix="gist-eval-audio-") as temp_dir:
            chunks = process_input(str(audio), output_dir=temp_dir)
            language = "hinglish" if args.provider == "sarvam" else sample.get("language", "english")
            started = time.perf_counter()
            hypothesis = bounded_api_call(
                lambda: transcribe_all(chunks, language=language),
                max_retries=args.max_retries,
            )
            latency = time.perf_counter() - started
        reference = sample["reference_transcript"]
        output.append({
            "id": sample.get("id", ""),
            "provider": args.provider,
            "language": language,
            "wer": float(wer(reference, hypothesis)),
            "cer": float(cer(reference, hypothesis)),
            "transcription_latency_sec": round(latency, 4),
            "reference_transcript": reference,
            "hypothesis": hypothesis,
        })
        if args.request_delay:
            time.sleep(max(0, args.request_delay))

    metrics = {
        "wer_mean": sum(row["wer"] for row in output) / len(output),
        "cer_mean": sum(row["cer"] for row in output) / len(output),
        "transcription_latency_sec_mean": sum(row["transcription_latency_sec"] for row in output) / len(output),
        "n": len(output),
    }
    result_path = write_result("transcription", output, metrics, args.output_dir)
    print(f"Saved verified-reference evaluation: {result_path}")


if __name__ == "__main__":
    main()
