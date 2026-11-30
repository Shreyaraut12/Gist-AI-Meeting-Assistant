"""Supadata adapter for retrieving existing YouTube captions only."""
from __future__ import annotations

import time
from typing import Any

import requests
import streamlit as st

from core.settings import get_setting
from core.usage_limiter import get_usage_limiter
from utils.audio_processor import youtube_video_id

BASE_URL = "https://api.supadata.ai/v1"
REQUEST_TIMEOUT = 30
MAX_POLL_SECONDS = 100


class SupadataError(RuntimeError):
    """Safe, user-displayable error that never includes request credentials."""


def _timestamp(milliseconds: int | float) -> str:
    seconds = max(0, int(float(milliseconds) / 1000))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _format_transcript(data: dict[str, Any]) -> str:
    content = data.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    lines = []
    for segment in content:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        offset = segment.get("offset")
        lines.append(f"[{_timestamp(offset)}] {text}" if offset is not None else text)
    return "\n".join(lines).strip()


def _request_json(url: str, api_key: str, *, params: dict | None = None) -> tuple[int, dict]:
    try:
        response = requests.get(
            url,
            headers={"x-api-key": api_key},
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.Timeout as exc:
        raise SupadataError("Supadata timed out while retrieving captions. Please retry.") from exc
    except requests.RequestException as exc:
        raise SupadataError("Could not connect to Supadata. Please retry shortly.") from exc

    try:
        payload = response.json()
    except ValueError:
        payload = {}
    return response.status_code, payload if isinstance(payload, dict) else {}


def _explain_error(status: int, payload: dict) -> SupadataError:
    code = str(payload.get("error", "")).lower()
    if status == 401 or code == "unauthorized":
        message = "Supadata rejected the API key. Check SUPADATA_API_KEY in your environment or Streamlit Secrets."
    elif status == 402 or status == 429 or code in {"limit-exceeded", "upgrade-required"}:
        message = "Supadata credits or request quota are exhausted, or the rate limit was reached. Try again later."
    elif status == 206 or code == "transcript-unavailable":
        message = "Supadata found no existing captions for this video. AI transcription is disabled to protect credits."
    elif status == 404:
        message = "Supadata could not find this public video or transcript."
    elif status == 403:
        message = "This video is restricted or cannot be accessed by Supadata."
    elif status >= 500:
        message = "Supadata is temporarily unavailable. Please retry shortly."
    else:
        message = "Supadata could not retrieve this transcript. Check the YouTube URL and try again."
    return SupadataError(message)


def _fetch_native(url: str, language: str, api_key: str) -> str:
    # Shared process cap bounds public-app requests while cache hits cost no quota.
    if not get_usage_limiter().consume("supadata", 20):
        raise SupadataError("The app's daily Supadata request limit has been reached. Please try tomorrow.")
    lang = "hi" if language.lower() == "hinglish" else "en"
    status, payload = _request_json(
        f"{BASE_URL}/transcript",
        api_key,
        params={"url": url, "lang": lang, "mode": "native", "text": "false"},
    )
    if status == 202 and payload.get("jobId"):
        job_id = str(payload["jobId"])
        deadline = time.monotonic() + MAX_POLL_SECONDS
        while time.monotonic() < deadline:
            time.sleep(1)
            poll_status, result = _request_json(f"{BASE_URL}/transcript/{job_id}", api_key)
            if poll_status >= 400:
                raise _explain_error(poll_status, result)
            job_state = result.get("status")
            if job_state == "completed":
                payload = result
                break
            if job_state == "failed":
                raise SupadataError("Supadata could not complete the caption request.")
        else:
            raise SupadataError("Supadata is still processing this transcript. Please retry shortly.")
    elif status not in (200, 206):
        raise _explain_error(status, payload)
    elif status == 206:
        raise _explain_error(status, payload)

    transcript = _format_transcript(payload)
    if not transcript:
        raise SupadataError("Supadata returned no usable caption text for this video.")
    return transcript


@st.cache_data(show_spinner=False, ttl=86400, max_entries=256)
def _cached_native_transcript(video_id: str, language: str, _api_key: str) -> str:
    # The key is an internal cache argument only and is never logged or displayed.
    url = f"https://www.youtube.com/watch?v={video_id}"
    return _fetch_native(url, language, _api_key)


def fetch_supadata_transcript(url: str, language: str = "english") -> str:
    """Fetch existing, timestamped YouTube captions; never invokes AI generation."""
    api_key = get_setting("SUPADATA_API_KEY")
    if not api_key:
        raise SupadataError("SUPADATA_API_KEY is not configured.")
    video_id = youtube_video_id(url)
    return _cached_native_transcript(video_id, language, api_key)
