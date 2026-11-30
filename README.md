# Gist — AI Meeting Assistant

Gist turns a meeting recording or YouTube link into a transcript, a concise summary, action items, decisions, open questions, and a transcript-aware chat.

## Features

- Transcribes English audio locally with OpenAI Whisper (`base` by default).
- Transcribes Hinglish through Sarvam AI.
- Uses Groq for meeting titles, map-reduce summaries, action items, decisions, open questions, and chat.
- Exports a concise Summary PDF or a Full Report PDF with session details and generated insights; transcripts and chat history are not included in exports.
- Builds a per-session Chroma index with CPU Hugging Face embeddings.
- Accepts YouTube links or uploaded audio/video files.
- Retrieves existing public YouTube captions through Supadata first when `SUPADATA_API_KEY` is configured, then preserves the local yt-dlp/Whisper and public-caption fallbacks. Pasted transcripts remain supported.
- Limits media to 100 MB and 30 minutes and removes temporary media after transcription.

## Architecture

`app.py` is the Streamlit entry point. `utils/audio_processor.py` downloads or accepts media, checks its limits, converts it with FFmpeg, and creates chunks. `core/transcriber.py` lazily loads the cached CPU Whisper model or sends Hinglish audio pieces to Sarvam. `core/summarize.py`, `core/extractor.py`, and `core/rag_engine.py` use the shared Groq client from `core/llm.py`. RAG passes short transcripts directly as full context; longer transcripts use a session-isolated in-memory Chroma index with overlapping chunks and multi-facet retrieval for compound task questions. The embedding model is cached per app process.

## Tech stack

Python, Streamlit, PyTorch, OpenAI Whisper, Sarvam AI, Groq, LangChain LCEL, ChromaDB, Hugging Face Sentence Transformers, yt-dlp, pydub, and FFmpeg.

PDF reports are assembled in memory with ReportLab. Noto Sans Devanagari and HarfBuzz shaping support Hindi and Hinglish output.

YouTube audio uses `yt-dlp[default]` (including yt-dlp-ejs) and Deno for local runs and as a fallback. When `SUPADATA_API_KEY` is configured, YouTube links first use Supadata's documented transcript endpoint in `native` mode, which retrieves existing captions only and does not trigger AI transcription. Caption segments are retained with timestamps when returned. If no key is configured, the app keeps its yt-dlp/Whisper-first behavior and tries `youtube-transcript-api` captions if download fails. Supadata transcript results are cached in memory for 24 hours (up to 256 entries), and the app caps actual Supadata retrieval requests at 20 per process per UTC day. These in-memory controls reset when Streamlit Community Cloud restarts.

## Local setup

Recommended Python version: **3.12**. Install FFmpeg separately and make sure the `ffmpeg` executable is available on `PATH`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Put real keys in `.env` (never commit it). Groq is required for analysis and chat. Sarvam is required only for Hinglish transcription. To use the smaller Whisper model locally, uncomment `WHISPER_MODEL=small` in `.env`; without it, the app uses `base`.

For YouTube caption retrieval on Streamlit Community Cloud, create a Supadata API key and set `SUPADATA_API_KEY` in `.env` or Streamlit Secrets. The app requests `mode=native` so videos without existing captions do not automatically start paid AI transcription. Supadata supports the requested language where available and reports the language returned; if it is unavailable, its API may return another available caption language.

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
   SUPADATA_API_KEY = "your-supadata-api-key"
   ```

   `SARVAM_API_KEY` is needed only for Hinglish transcription. Do not put secrets in source code or commit a `secrets.toml` file.

5. Community Cloud installs Python packages from `requirements.txt` and Linux packages from `packages.txt`. `app.py` is the app entry point.

To check Supadata retrieval independently, set `SUPADATA_API_KEY` in the environment (or `.env`) and run `python test_supadata.py "https://www.youtube.com/watch?v=VIDEO_ID"`. The script only requests existing captions and prints transcript text; it never prints credentials.

## Evaluation

Optional offline and service-backed evaluation tools live in [`evaluation/`](evaluation/README.md). Their metric dependencies are isolated in `evaluation/requirements.txt` and are not installed on Streamlit Community Cloud. The evaluation guide includes independent commands for transcription, summarization, extraction, RAG configuration sweeps, and latency, with manually verified reference requirements.

## Deployment limits and privacy

- Whisper and the embedding model run on CPU. The first request downloads model weights; cold starts and longer meetings can be slow on free resources.
- Meeting media is limited to 100 MB and 30 minutes. Temporary media is removed after transcription. Chroma indexes are in memory and are isolated per Streamlit session; they do not survive a server restart.
- Per-session limits allow three analysis attempts and ten chat questions. Shared in-memory caps allow twenty analyses and one hundred chat questions per app process per UTC day. The shared caps reset if Community Cloud restarts the process, and there is no login or durable abuse prevention; public deployments should not be treated as a secure or durable service.
- YouTube and Supadata may restrict particular videos; Supadata can process only publicly accessible content that you are authorized to access and process. It cannot retrieve captions where none exist in native mode. If Supadata captions are unavailable, the app falls back to the existing audio/Whisper and `youtube-transcript-api` paths; if those are also blocked, paste a transcript or upload audio/video.
- Supadata API keys, free-tier credit availability, and provider rate limits are managed by Supadata. The app's 20-request daily cap and transcript cache are in-memory safeguards, not durable abuse prevention; both reset after a process restart. The native endpoint costs one credit per successful existing transcript according to Supadata's current pricing; verify current plan quotas in its dashboard.
- Groq and Sarvam have their own quotas and availability limits. Their APIs may reject requests when an account reaches its applicable limits.
- Community Cloud has limited RAM and CPU. Very long, noisy, or high-resolution media may still fail despite the app's limits.
