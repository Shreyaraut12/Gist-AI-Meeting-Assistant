"""Manual integration check for Supadata native YouTube caption retrieval.

Usage: python test_supadata.py https://www.youtube.com/watch?v=VIDEO_ID [english|hinglish]
Requires SUPADATA_API_KEY in the environment or a local .env file.
"""
import argparse
import os
import sys

from core.supadata import SupadataError, fetch_supadata_transcript


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Supadata YouTube caption retrieval")
    parser.add_argument("url", nargs="?", help="Public YouTube video URL you are authorized to process")
    parser.add_argument("language", nargs="?", default="english", help="english, hinglish, or another app language")
    args = parser.parse_args()
    url = args.url or os.getenv("SUPADATA_TEST_URL", "").strip()
    if not url:
        try:
            url = input("Public YouTube URL to check: ").strip()
        except EOFError:
            url = ""
    if not url:
        print(
            'Provide a URL, for example: python test_supadata.py "https://www.youtube.com/watch?v=VIDEO_ID"',
            file=sys.stderr,
        )
        return 2

    try:
        transcript = fetch_supadata_transcript(url, args.language)
    except SupadataError as exc:
        print(f"Supadata retrieval failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Do not print arbitrary HTTP/request objects that might contain sensitive headers.
        print(f"Could not verify transcript: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("Supadata retrieval succeeded. Transcript preview:")
    print(transcript[:2000])
    if len(transcript) > 2000:
        print(f"\n... ({len(transcript)} characters total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
