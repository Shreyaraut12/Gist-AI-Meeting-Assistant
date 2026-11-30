from pathlib import Path
import logging
import re
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import parse_qs, urlparse

import yt_dlp
import ffmpeg
from pydub import AudioSegment

logger = logging.getLogger(__name__)

MAX_MEDIA_SIZE_BYTES = 100 * 1024 * 1024
MAX_DURATION_SECONDS = 30 * 60


def _check_media(path: Path, enforce_size_limit: bool = True) -> float:
    if enforce_size_limit and path.stat().st_size > MAX_MEDIA_SIZE_BYTES:
        raise ValueError("Media files must be 100 MB or smaller.")
    try:
        metadata = ffmpeg.probe(str(path))
        duration = float(metadata.get("format", {}).get("duration") or 0)
        has_audio = any(stream.get("codec_type") == "audio" for stream in metadata.get("streams", []))
    except Exception as exc:
        raise ValueError("Could not read this media file. Check that it is a valid audio or video file.") from exc
    if not duration:
        raise ValueError("The media file has no readable audio duration.")
    if not has_audio:
        raise ValueError("This file does not contain an audio track.")
    if duration > MAX_DURATION_SECONDS:
        raise ValueError("Meetings are limited to 30 minutes to fit the free cloud runtime.")
    return duration


def download_youtube_audio(url: str, output_dir: str | Path) -> str:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "%(id)s.%(ext)s"

    def duration_filter(info, *, incomplete=False):
        duration = info.get("duration")
        if duration and duration > MAX_DURATION_SECONDS:
            return "Videos longer than 30 minutes are not supported."
        return None

    deno_path = _find_deno()
    _log_media_tool_versions(deno_path)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(output_path),
        "max_filesize": MAX_MEDIA_SIZE_BYTES,
        "match_filter": duration_filter,
        "cachedir": False,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        # Keep diagnostics in the application logs, with URLs and headers redacted.
        "quiet": True,
        "no_warnings": False,
        "logger": _RedactingYtDlpLogger(),
        "noplaylist": True,
        "js_runtimes": {"deno": {"path": deno_path}} if deno_path else {"deno": {}},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = str(Path(ydl.prepare_filename(info)).with_suffix(".wav"))

    return filename


def _find_deno() -> str | None:
    """Find Deno from PATH or from the official cross-platform `deno` PyPI package."""
    deno_path = shutil.which("deno")
    if deno_path:
        return deno_path
    try:
        import deno

        return deno.find_deno_bin()
    except (ImportError, FileNotFoundError, OSError):
        return None


def _version(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
        output = (result.stdout or result.stderr).splitlines()
        return output[0].strip()[:120] if output else f"unavailable (exit {result.returncode})"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def _log_media_tool_versions(deno_path: str | None) -> None:
    logger.info("Media tools: yt-dlp=%s", yt_dlp.version.__version__)
    try:
        ejs_version = version("yt-dlp-ejs")
    except PackageNotFoundError:
        ejs_version = "not installed"
    logger.info("Media tools: yt-dlp-ejs=%s", ejs_version)
    logger.info("Media tools: FFmpeg=%s", _version(["ffmpeg", "-version"]))
    logger.info(
        "Media tools: JavaScript runtime=%s",
        _version([deno_path, "--version"]) if deno_path else "Deno unavailable",
    )


class _RedactingYtDlpLogger:
    """Forward useful yt-dlp messages without ever writing potentially signed URLs."""

    @staticmethod
    def _safe_message(message) -> str:
        message = str(message)
        # URLs can contain signed query parameters and are not needed to diagnose this issue.
        import re

        return re.sub(r"https?://\S+", "[URL redacted]", message)[:500]

    def debug(self, message):
        if message.startswith("[debug] "):
            logger.debug("yt-dlp: %s", self._safe_message(message[8:]))

    def info(self, message):
        logger.info("yt-dlp: %s", self._safe_message(message))

    def warning(self, message):
        logger.warning("yt-dlp: %s", self._safe_message(message))

    def error(self, message):
        logger.error("yt-dlp: %s", self._safe_message(message))


def youtube_video_id(url: str) -> str:
    """Extract a video ID from common YouTube URL forms without logging the URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = [part for part in parsed.path.split("/") if part]
            candidate = parts[1] if len(parts) > 1 and parts[0] in {"shorts", "embed", "live"} else ""
    else:
        candidate = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("That YouTube link does not contain a valid video ID.")
    return candidate


def fetch_youtube_captions(url: str, language: str = "english") -> str:
    """Fetch publicly available captions; this does not authenticate or bypass restrictions."""
    from youtube_transcript_api import YouTubeTranscriptApi

    preferred_languages = ["hi", "en"] if language.lower() == "hinglish" else ["en", "hi"]
    fetched = YouTubeTranscriptApi().fetch(
        youtube_video_id(url), languages=preferred_languages
    )
    return " ".join(snippet.text.strip() for snippet in fetched if snippet.text.strip()).strip()


def convert_to_wav(input_path: str | Path, output_dir: str | Path) -> str:
    """Convert any audio/video file to mono WAV format."""
    input_path = Path(input_path)
    output_path = Path(output_dir) / f"{input_path.stem}_converted.wav"
    try:
        (
            ffmpeg.input(str(input_path))
            .output(str(output_path), ac=1, ar=16000, acodec="pcm_s16le", format="wav")
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        raise ValueError("FFmpeg could not decode this media file. Try another audio/video file.") from exc

    return str(output_path)


def chunk_audio(wav_path: str, output_dir: str | Path, chunk_minutes: int = 10) -> list[str]:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    output_dir = Path(output_dir)
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = output_dir / f"chunk_{i:03d}.wav"
        chunk.export(str(chunk_path), format="wav")
        chunks.append(str(chunk_path))

    return chunks


def process_input(source: str, output_dir: str | Path = "downloads") -> list[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source, output_dir)
    else:
        print("Detected local file.")
        input_path = Path(source).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError("The selected file could not be found.")
        wav_path = str(input_path)

    _check_media(Path(wav_path), enforce_size_limit=not source.startswith(("http://", "https://")))

    print("Converting to mono WAV...")
    wav_path = convert_to_wav(wav_path, output_dir)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path, output_dir)

    print(f"Audio ready - {len(chunks)} chunk(s) created.")

    return chunks


if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ")
    chunks = process_input(source)
    print(chunks)
