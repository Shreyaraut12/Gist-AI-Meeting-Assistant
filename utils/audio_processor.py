from pathlib import Path

import yt_dlp
import ffmpeg
from pydub import AudioSegment

MAX_MEDIA_SIZE_BYTES = 100 * 1024 * 1024
MAX_DURATION_SECONDS = 30 * 60


def _check_media(path: Path) -> float:
    if path.stat().st_size > MAX_MEDIA_SIZE_BYTES:
        raise ValueError("Media files must be 100 MB or smaller.")
    try:
        metadata = ffmpeg.probe(str(path))
        duration = float(metadata.get("format", {}).get("duration") or 0)
    except Exception as exc:
        raise ValueError("Could not read this media file. Check that it is a valid audio or video file.") from exc
    if not duration:
        raise ValueError("The media file has no readable audio duration.")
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
        "quiet": False,
        "verbose": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = str(Path(ydl.prepare_filename(info)).with_suffix(".wav"))

    return filename


def convert_to_wav(input_path: str | Path, output_dir: str | Path) -> str:
    """Convert any audio/video file to mono WAV format."""
    input_path = Path(input_path)
    output_path = Path(output_dir) / f"{input_path.stem}_converted.wav"
    audio = AudioSegment.from_file(str(input_path))
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(str(output_path), format="wav")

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

    _check_media(Path(wav_path))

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
