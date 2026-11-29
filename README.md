# Gist — AI Meeting Assistant

Gist turns a meeting recording or YouTube link into a transcript, a concise summary, action items, decisions, open questions, and a transcript-aware chat.

## Features

- Transcribes English audio locally with OpenAI Whisper (`base` by default).
- Transcribes Hinglish through Sarvam AI.
- Uses Groq for meeting titles, map-reduce summaries, action items, decisions, open questions, and chat.
- Builds a per-session Chroma index with CPU Hugging Face embeddings.
- Accepts YouTube links or uploaded audio/video files.
- Falls back to publicly available YouTube captions when audio download fails, and accepts pasted transcripts.
- Limits media to 100 MB and 30 minutes and removes temporary media after transcription.

## Architecture

`app.py` is the Streamlit entry point. `utils/audio_processor.py` downloads or accepts media, checks its limits, converts it with FFmpeg, and creates chunks. `core/transcriber.py` lazily loads the cached CPU Whisper model or sends Hinglish audio pieces to Sarvam. `core/summarize.py`, `core/extractor.py`, and `core/rag_engine.py` use the shared Groq client from `core/llm.py`. `core/vector_store.py` creates a unique in-memory Chroma collection for each app session and caches the embedding model.

## Tech stack

Python, Streamlit, PyTorch, OpenAI Whisper, Sarvam AI, Groq, LangChain LCEL, ChromaDB, Hugging Face Sentence Transformers, yt-dlp, pydub, and FFmpeg.

YouTube audio uses `yt-dlp[default]` (including yt-dlp-ejs) and Deno. If audio download fails, Gist attempts to fetch publicly available captions with `youtube-transcript-api`; this fallback uses an undocumented YouTube web-client endpoint and is not guaranteed to work, especially from cloud hosting IPs. No cookies or proxy services are configured. Users can upload a recording or paste a transcript if YouTube blocks the app.

## Local setup

Recommended Python version: **3.12**. Install FFmpeg separately and make sure the `ffmpeg` executable is available on `PATH`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Put real keys in `.env` (never commit it). Groq is required for analysis and chat. Sarvam is required only for Hinglish transcription. To use the smaller Whisper model locally, uncomment `WHISPER_MODEL=small` in `.env`; without it, the app uses `base`.

Run the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux/macOS, create the virtual environment with `python3.12 -m venv .venv`, activate it, and use `python -m pip install -r requirements.txt` followed by `python -m streamlit run app.py`.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository. Keep `.env`, `.venv`, downloaded media, and local data out of the repository; `.gitignore` covers these paths.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Select Python **3.12** in Advanced settings.
4. Add secrets in the deployment settings:

   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   SARVAM_API_KEY = "your-sarvam-api-key"
   ```

   `SARVAM_API_KEY` is needed only for Hinglish transcription. Do not put secrets in source code or commit a `secrets.toml` file.

5. Community Cloud installs Python packages from `requirements.txt` and Linux packages from `packages.txt`. `app.py` is the app entry point.

## Deployment limits and privacy

- Whisper and the embedding model run on CPU. The first request downloads model weights; cold starts and longer meetings can be slow on free resources.
- Meeting media is limited to 100 MB and 30 minutes. Temporary media is removed after transcription. Chroma indexes are in memory and are isolated per Streamlit session; they do not survive a server restart.
- Per-session limits allow three analysis attempts and ten chat questions. Shared in-memory caps allow twenty analyses and one hundred chat questions per app process per UTC day. The shared caps reset if Community Cloud restarts the process, and there is no login or durable abuse prevention; public deployments should not be treated as a secure or durable service.
- YouTube may restrict automated downloads or particular videos. Upload the recording if a YouTube download fails.
- Caption retrieval uses the third-party `youtube-transcript-api` package. Its maintainers note that YouTube blocks many cloud-provider IPs and that the endpoint it uses is undocumented, so caption fallback may also fail on Community Cloud. In that case, upload audio/video or paste the transcript.
- Groq and Sarvam have their own quotas and availability limits. Their APIs may reject requests when an account reaches its applicable limits.
- Community Cloud has limited RAM and CPU. Very long, noisy, or high-resolution media may still fail despite the app's limits.
