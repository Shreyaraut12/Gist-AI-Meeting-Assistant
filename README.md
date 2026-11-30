# Gist - AI Meeting Assistant

**Turn a meeting recording or YouTube video into a summary, follow-ups, and a searchable conversation.**

Gist takes a YouTube URL, an audio/video file, or a pasted transcript and produces a meeting title, summary, action items, decisions, and open questions. A transcript-grounded chatbot lets you ask follow-up questions without searching through the recording yourself. It is intended for meeting reviews, project handoffs, and finding owners or dates discussed in a call.

**Live app:** [Streamlit Community Cloud](https://YOUR-APP-NAME.streamlit.app) — replace this placeholder with the deployed app URL.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C)](https://www.langchain.com/)

## Application preview

| Preview | Screenshot |
|:--|:--|
| Dashboard | ![Gist dashboard](screenshots/image.png) |
| YouTube summary | ![YouTube transcript and meeting summary](screenshots/result2.png) |
| Meeting insights and action items | ![Action items, decisions, open questions, and transcript](screenshots/meeting-result-3.png) |
| Transcript chat | ![RAG chatbot conversation](screenshots/meeting-result-4.png) |
| PDF export menu | ![Summary and full report PDF export options](screenshots/result3.png) |

## Features

- **YouTube videos:** Retrieves existing captions through Supadata when configured. Audio download and public-caption fallback paths remain available.
- **Audio and video files:** Accepts uploads up to 100 MB and 30 minutes; FFmpeg converts media to mono, 16 kHz WAV before transcription.
- **Transcript input:** Paste an existing transcript to skip media processing.
- **Transcription:** Local CPU Whisper for the English route; Sarvam speech-to-text translation for the Hinglish route. YouTube caption retrieval prefers English or Hindi and can return another available caption language.
- **Meeting insights:** Generates a title and a Map-Reduce summary, then extracts action items with owners and deadlines, key decisions, and open questions.
- **Transcript chat:** Answers questions using the transcript, with broader retrieval for compound questions and a full-context path for short transcripts.
- **PDF exports:** Downloads a Summary PDF or Full Report PDF. Exports are generated in memory and omit transcripts and chat history.

## System architecture

```mermaid
flowchart TD
    UI[Streamlit interface]

    UI --> YT[YouTube URL]
    UI --> AV[Audio or video upload]
    UI --> TXT[Pasted transcript]

    YT -->|Key configured; native captions only| SD[Supadata transcript API]
    SD -->|Transcript available| TRANSCRIPT[Transcript]
    SD -->|Unavailable or not configured| YTDLP[yt-dlp audio download]
    YTDLP -->|Download succeeds| FFMPEG[FFmpeg conversion and chunking]
    FFMPEG --> ASR{Transcription route}
    ASR -->|English| WHISPER[Whisper on CPU]
    ASR -->|Hinglish| SARVAM[Sarvam speech-to-text translation]
    WHISPER --> TRANSCRIPT
    SARVAM --> TRANSCRIPT
    YTDLP -->|Download fails| YTCAP[youtube-transcript-api captions]
    YTCAP --> TRANSCRIPT

    AV --> FFMPEG
    TXT --> PIPELINE[Common transcript pipeline]
    TRANSCRIPT --> PIPELINE

    PIPELINE --> GROQ[LangChain LCEL and Groq]
    GROQ --> TITLE[Generated title]
    GROQ --> SUMMARY[Map-Reduce summary]
    GROQ --> EXTRACT[Actions, decisions, and questions]

    PIPELINE --> CONTEXT{Transcript length}
    CONTEXT -->|Up to 12,000 characters| FULL[Full transcript context]
    CONTEXT -->|Longer transcript| EMBED[Hugging Face embeddings]
    EMBED --> CHROMA[Session-isolated ChromaDB]
    CHROMA --> RETRIEVAL[Similarity retrieval]
    FULL --> CHAT[Grounded chat through Groq]
    RETRIEVAL --> CHAT

    TITLE --> RESULTS[Streamlit results]
    SUMMARY --> RESULTS
    EXTRACT --> RESULTS
    CHAT --> RESULTS
    RESULTS --> PDF[In-memory Summary or Full Report PDF]
```

## Technical implementation

- **Transcript-first YouTube flow:** When `SUPADATA_API_KEY` is set, Gist requests `mode=native`, which retrieves existing captions without automatically starting AI transcription. Successful transcripts are cached in memory for 24 hours, with a per-process daily request cap.
- **Fallbacks:** If Supadata is unavailable, the app tries its existing yt-dlp audio route. When download fails, it tries public captions with `youtube-transcript-api`. Cloud access to YouTube can still be restricted.
- **Speech recognition:** Whisper runs locally on CPU. Sarvam is called in 25-second pieces and returns an English translation for the Hinglish route.
- **Summarization:** The transcript is split into 3,000-character chunks with 200-character overlap. Groq summarizes each chunk, then combines the partial summaries.
- **RAG:** Short transcripts up to 12,000 characters are passed whole as context. Longer transcripts are split into 1,000-character chunks with 180-character overlap and indexed in session-isolated ChromaDB. Similarity retrieval uses top-k 8; compound task questions trigger additional deterministic searches for task, owner, and deadline context.
- **Grounding:** The chatbot is instructed to use only transcript evidence, preserve uncertain technical terms as transcribed, and abstain when the requested information is absent.
- **Session and resource controls:** Streamlit session state holds results and chat history. Whisper, embeddings, transcript cache, and daily usage caps use in-memory caching; they reset when the app process restarts.
- **PDFs:** ReportLab builds PDFs in memory, with Noto Sans Devanagari and HarfBuzz shaping for Hindi/Hinglish text.

## Tech stack

| Technology | Purpose |
|:--|:--|
| Python 3.12 | Application runtime (recommended in the project setup) |
| Streamlit | Web interface and session state |
| Groq `openai/gpt-oss-20b` | Titles, summaries, extraction, and chatbot answers |
| LangChain LCEL | Prompt and model pipelines |
| Supadata Transcript API | Existing YouTube caption retrieval |
| OpenAI Whisper `base` | Local CPU transcription by default |
| Sarvam `saaras:v2.5` | Hinglish speech-to-text translation |
| Hugging Face `all-MiniLM-L6-v2` | CPU sentence embeddings |
| ChromaDB | Per-session vector search for longer transcripts |
| FFmpeg and pydub | Media conversion and chunking |
| yt-dlp and Deno | YouTube audio download fallback |
| `youtube-transcript-api` | Public-caption fallback after a failed audio download |
| ReportLab and HarfBuzz | In-memory PDF generation and script shaping |

## Evaluation and results

The repository includes independent runners for transcription, summarization, extraction, RAG, and latency. The only recorded evaluation run currently available is a four-question **synthetic RAG set**, not a benchmark of real meetings. Its manually written cases cover simple, compound, paraphrased, and unanswerable questions.

| Metric | Recorded result | Scope and status |
|:--|--:|:--|
| Answer correctness, token-F1 proxy | 0.6205 | Mean over 3 answerable synthetic questions; not the full RAGAS metric |
| Context precision, evidence proxy | 1.0000 | Exact annotated-evidence coverage proxy |
| Context recall, evidence proxy | 1.0000 | Exact annotated-evidence coverage proxy |
| Retrieval latency | 0.0577 s | Mean over 4 questions in this local run |
| Chatbot response latency | 0.7773 s | Mean over 4 questions in this local run |

The recorded RAG configuration was chunk size **1,000**, overlap **180**, and top-k **8**. The results are from four synthetic questions and should not be interpreted as accuracy on production meeting data. Context precision and recall are exact evidence phrase proxies; answer correctness is token-overlap F1. The manual review CSV is still blank for answer relevancy, faithfulness, and human hallucination review.

To compare RAG configurations, use `evaluation/rag.py` with comma-separated chunk sizes, overlaps, and top-k values. Each setting issues chatbot requests, so start with a small dataset and grid. Evaluation dependencies are kept in `evaluation/requirements.txt`, outside production requirements.

## Deployment challenges and solutions

| Challenge | Current handling | Status |
|:--|:--|:--|
| Windows Application Control blocked PyTorch DLLs | The project pins CPU-only PyTorch wheels and recommends a clean project virtual environment. Application Control remains specific to the machine’s policy. | Environment-dependent |
| Mistral API returned a 402 billing error | The current implementation uses Groq through `ChatGroq` and `GROQ_API_KEY`; no Mistral client remains. | Migrated |
| YouTube audio downloads can return HTTP 403 on Streamlit Cloud | Supadata caption retrieval is tried first when configured; yt-dlp remains as a fallback. Cloud download restrictions can still apply. | Mitigated |
| Public caption retrieval can fail from cloud hosts | Supadata native captions are preferred; `youtube-transcript-api` remains a fallback after audio download failure. | Mitigated for videos with accessible captions |
| Videos have no available captions | Native mode does not trigger AI transcription. Existing audio/Whisper fallback may work, otherwise the user can paste a transcript or upload media. | Remaining limitation |
| Streamlit Cloud has limited memory and package constraints | CPU-only PyTorch, media limits, cached models, pinned dependencies, `pyarrow<25`, and separate evaluation extras reduce pressure. CPU and memory limits still affect larger requests. | Mitigated, not eliminated |

## Local setup

Install FFmpeg separately and make sure it is available on `PATH`. Then clone the repository and create the recommended Python 3.12 environment:

```powershell
git clone https://github.com/Shreyaraut12/Gist-AI-Meeting-Assistant.git
cd Gist-AI-Meeting-Assistant

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your own credentials in `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
SARVAM_API_KEY=your_sarvam_api_key
SUPADATA_API_KEY=your_supadata_api_key
```

Groq is required for analysis and chat. Sarvam is used for the Hinglish transcription route. Supadata is recommended for YouTube caption retrieval, especially on Streamlit Cloud.

Start the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```
