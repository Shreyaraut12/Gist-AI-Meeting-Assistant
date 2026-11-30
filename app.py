import html
import hashlib
import logging
import re
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import fetch_youtube_captions, process_input
from core.supadata import fetch_supadata_transcript, SupadataError
from core.settings import get_setting
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from core.llm import explain_groq_error
from core.usage_limiter import get_usage_limiter
from core.pdf_export import build_pdf, make_filename

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_ANALYSES_PER_SESSION = 3
MAX_CHAT_QUESTIONS_PER_SESSION = 10
MAX_ANALYSES_PER_DAY = 20
MAX_CHAT_QUESTIONS_PER_DAY = 100

# ─── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gist",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Styles ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0c0c0d;
    --card: #151517;
    --card-2: #1c1c1f;
    --line: #26262a;
    --text: #ededed;
    --muted: #8a8a90;
    --accent: #ff6a3d;
    --accent-soft: rgba(255, 106, 61, 0.12);
    --ok: #3ecf8e;
}

/* Typography (leave Material icon spans alone so expander/arrow icons keep working) */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp div:not([data-testid="stIconMaterial"]) {
    font-family: 'Manrope', system-ui, sans-serif;
}
.stApp { background: var(--bg); }

/* Hide Streamlit chrome + sidebar entirely */
header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"], #MainMenu, footer { display: none !important; }

.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px; }

/* ── Cards (any container created with key="card-…" or "topbar") ── */
[class*="st-key-card"], .st-key-topbar {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.1rem 1.25rem 1.25rem;
}
.st-key-topbar { padding: 0.6rem 0.75rem 0.6rem 1.1rem; }

[class*="st-key-card"] p, [class*="st-key-card"] li {
    color: #cfcfd4; font-size: 0.9rem; line-height: 1.65;
}
[class*="st-key-card"] strong { color: var(--text); }

.card-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.6rem; }
.card-label { font-size: 0.9rem; font-weight: 700; color: var(--text); }
.pill {
    font-size: 0.72rem; font-weight: 600; color: var(--muted);
    background: var(--card-2); border: 1px solid var(--line);
    padding: 0.2rem 0.6rem; border-radius: 999px;
}
.pill-accent { color: var(--accent); background: var(--accent-soft); border-color: rgba(255,106,61,.25); }

/* ── Brand ── */
.brand { min-height: 42px; display: flex; align-items: center; gap: 0.6rem; font-weight: 800; font-size: 1.15rem; line-height: 1; color: var(--text); transform: translateY(-7px); }
.brand-mark {
    width: 26px; height: 26px; border-radius: 8px; background: var(--accent);
    display: inline-flex; align-items: center; justify-content: center; gap: 2px;
}
.brand-mark i { display: block; width: 3px; border-radius: 2px; background: #fff; }

/* ── Inputs & buttons ── */
[data-baseweb="input"], [data-baseweb="select"] > div { border-radius: 10px !important; }
.stForm [data-testid="InputInstructions"] { display: none !important; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
    border-radius: 10px; font-weight: 600;
}

/* ── Stepper ── */
.steps { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.9rem 0 0.2rem; }
.step {
    display: flex; align-items: center; gap: 0.45rem;
    font-size: 0.78rem; font-weight: 600; color: var(--muted);
    background: var(--card); border: 1px solid var(--line);
    padding: 0.4rem 0.75rem; border-radius: 999px;
}
.step .dot { width: 7px; height: 7px; border-radius: 50%; background: #3a3a40; }
.step.active { color: var(--text); border-color: rgba(255,106,61,.4); }
.step.active .dot { background: var(--accent); animation: blink 1.2s ease-in-out infinite; }
.step.done { color: var(--text); }
.step.done .dot { background: var(--ok); }
@keyframes blink { 50% { opacity: .35; } }

/* ── Page header ── */
.eyebrow { font-size: 0.75rem; font-weight: 600; color: var(--muted); margin: 1.4rem 0 0.25rem; }
.page-title { font-size: 1.75rem; font-weight: 800; color: var(--text); line-height: 1.25; margin: 0 0 1rem; }

/* ── Stat tiles ── */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.9rem; margin-bottom: 0.9rem; }
.stat { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.15rem; }
.stat-top { display: flex; justify-content: space-between; align-items: center; }
.stat-label { font-size: 0.8rem; font-weight: 600; color: var(--muted); }
.stat-value { font-size: 1.7rem; font-weight: 800; color: var(--text); margin: 0.35rem 0 0.15rem; font-variant-numeric: tabular-nums; }
.stat-foot { font-size: 0.72rem; color: var(--muted); }
@media (max-width: 900px) { .stats { grid-template-columns: repeat(2, 1fr); } }

/* ── Chat ── */
.msg { display: flex; flex-direction: column; margin-bottom: 0.75rem; }
.msg.user { align-items: flex-end; }
.msg .who { font-size: 0.7rem; font-weight: 700; color: var(--muted); margin-bottom: 0.2rem; }
.bubble { max-width: 88%; padding: 0.6rem 0.85rem; border-radius: 12px; font-size: 0.88rem; line-height: 1.55; color: var(--text); }
.msg.user .bubble { background: var(--accent-soft); border: 1px solid rgba(255,106,61,.22); border-bottom-right-radius: 4px; }
[class*="st-key-chat-answer-"] { width: 88%; background: var(--card-2); border: 1px solid var(--line); border-radius: 12px; border-bottom-left-radius: 4px; padding: 0.6rem 0.85rem; margin-bottom: 0.75rem; color: var(--text); }
[class*="st-key-chat-answer-"] table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
[class*="st-key-chat-answer-"] th { color: var(--accent); text-align: left; border-bottom: 1px solid var(--line); padding: 0.35rem; }
[class*="st-key-chat-answer-"] td { color: var(--text); border-bottom: 1px solid var(--line); padding: 0.35rem; vertical-align: top; }
[class*="st-key-chat-answer-"] ul, [class*="st-key-chat-answer-"] ol { padding-left: 1.3rem; }
.chat-empty { color: var(--muted); font-size: 0.85rem; padding: 2.5rem 0.5rem; text-align: center; }
.chat-empty b { color: var(--text); font-weight: 600; }

/* ── Transcript ── */
.transcript { font-size: 0.85rem; line-height: 1.8; color: #b4b4ba; white-space: pre-wrap; word-break: break-word; }

/* ── Empty state ── */
.empty { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 2.5rem 2.25rem; margin-top: 1rem; }
.empty h2 { font-size: 2rem; font-weight: 800; color: var(--text); margin: 0.3rem 0 0.5rem; }
.empty p.lead { color: var(--muted); font-size: 0.95rem; max-width: 520px; margin: 0 0 2rem; }
.how { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; }
.how div { background: var(--card-2); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.1rem; }
.how .n { font-size: 0.75rem; font-weight: 700; color: var(--accent); }
.how .t { font-weight: 700; color: var(--text); margin: 0.35rem 0 0.25rem; }
.how .d { font-size: 0.82rem; color: var(--muted); line-height: 1.55; }
@media (max-width: 900px) { .how { grid-template-columns: 1fr; } }
</style>
""", unsafe_allow_html=True)

# ─── Session state ──────────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "pipeline_steps": {},
    "session_id": uuid.uuid4().hex,
    "analysis_attempts": 0,
    "chat_questions": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

STEPS = [
    ("audio", "Audio"),
    ("transcript", "Transcribe"),
    ("title", "Title"),
    ("summary", "Summary"),
    ("extract", "Extract"),
    ("rag", "Prepare chat"),
]

# ─── Helpers ────────────────────────────────────────────────────────────────────
ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


def count_items(text: str) -> int:
    return len(ITEM_RE.findall(text or ""))


def esc(text: str) -> str:
    return html.escape(str(text or "")).replace("\n", "<br>")


def card_head(label: str, pill: str = "", accent: bool = False) -> str:
    pill_html = f'<span class="pill {"pill-accent" if accent else ""}">{pill}</span>' if pill else ""
    return f'<div class="card-head"><span class="card-label">{label}</span>{pill_html}</div>'


def steps_html(steps: dict) -> str:
    chips = "".join(
        f'<div class="step {steps.get(k, "pending")}"><span class="dot"></span>{label}</div>'
        for k, label in STEPS
    )
    return f'<div class="steps">{chips}</div>'


# ─── Top bar (replaces the sidebar) ─────────────────────────────────────────────
with st.container(key="topbar"):
    with st.form("analyse_form", border=False):
        c_brand, c_src, c_lang, c_btn = st.columns([1.1, 5, 1.4, 1.2], vertical_alignment="center")
        with c_brand:
            st.markdown(
                '<div class="brand"><span class="brand-mark">'
                '<i style="height:8px"></i><i style="height:14px"></i><i style="height:10px"></i>'
                '</span>Gist</div>',
                unsafe_allow_html=True,
            )
        with c_src:
            source = st.text_input(
                "Source",
                placeholder="Paste a YouTube link or a local file path (/path/to/meeting.mp4)",
                label_visibility="collapsed",
            )
        with c_lang:
            language = st.selectbox(
                "Language", ["english", "hinglish"],
                format_func=str.capitalize, label_visibility="collapsed",
            )
        with c_btn:
            run_btn = st.form_submit_button("Analyse", type="primary", use_container_width=True)

uploaded_file = st.file_uploader(
    "Or upload audio/video",
    type=["mp3", "wav", "m4a", "mp4", "mpeg", "mpga", "webm", "mov"],
    help="Maximum 100 MB and 30 minutes. You can also paste a YouTube link above.",
)
direct_transcript = st.text_area(
    "Or paste a transcript",
    placeholder="Paste an existing meeting transcript to generate insights without audio processing.",
    help="When provided, the pasted transcript is used instead of the link or uploaded file.",
    height=110,
)

progress_slot = st.empty()
status_slot = st.empty()

# ─── Run pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    upload_hash = (
        hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
        if uploaded_file is not None else ""
    )
    direct_transcript = direct_transcript.strip()
    source_key = (
        f"text:{hashlib.sha256(direct_transcript.encode('utf-8')).hexdigest()}"
        if direct_transcript else (
            f"upload:{uploaded_file.name}:{uploaded_file.size}:{upload_hash}"
            if uploaded_file is not None else source.strip()
        )
    )
    if not direct_transcript and uploaded_file is not None and uploaded_file.size > MAX_UPLOAD_BYTES:
        status_slot.error("Uploads must be 100 MB or smaller.")
    elif not source_key:
        status_slot.error("Paste a YouTube link or a file path first.")
    elif st.session_state.analysis_attempts >= MAX_ANALYSES_PER_SESSION:
        status_slot.error("This session has reached its meeting analysis limit. Please try again later.")
    elif not get_usage_limiter().consume("analysis", MAX_ANALYSES_PER_DAY):
        status_slot.error("Today's shared analysis limit has been reached. Please try again tomorrow.")
    else:
        st.session_state.analysis_attempts += 1
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state
            progress_slot.markdown(steps_html(st.session_state.pipeline_steps), unsafe_allow_html=True)

        try:
            cached = st.session_state.get("transcript_cache", {})
            if cached.get("source") == source_key and cached.get("language") == language:
                transcript = cached["transcript"]
                transcript_source = cached.get("transcript_source", "Whisper")
                update_step("audio", "done")
                update_step("transcript", "done")
            else:
                if direct_transcript:
                    transcript = direct_transcript
                    transcript_source = "Pasted transcript"
                    update_step("audio", "done")
                    update_step("transcript", "done")
                else:
                    with tempfile.TemporaryDirectory(prefix="gist-") as working_dir:
                        if uploaded_file is not None:
                            safe_name = Path(uploaded_file.name.replace("\\", "/")).name
                            media_path = Path(working_dir) / safe_name
                            media_path.write_bytes(uploaded_file.getbuffer())
                            media_source = str(media_path)
                        else:
                            media_source = source.strip()

                        is_youtube = media_source.startswith(("http://", "https://"))
                        supadata_error = None
                        transcript = ""
                        # Supadata native mode is preferred whenever configured, and only
                        # retrieves existing captions. Local installs without a key retain
                        # the original yt-dlp/Whisper-first behavior.
                        if is_youtube and get_setting("SUPADATA_API_KEY"):
                            update_step("audio", "done")
                            update_step("transcript", "active")
                            try:
                                transcript = fetch_supadata_transcript(media_source, language)
                                transcript_source = "Supadata captions"
                                logger.info("Supadata caption retrieval succeeded")
                            except SupadataError as exc:
                                supadata_error = exc
                                logger.warning("Supadata caption retrieval failed: %s", exc)

                        if transcript:
                            update_step("transcript", "done")
                        else:
                            update_step("audio", "active")
                            try:
                                chunks = process_input(media_source, output_dir=working_dir)
                            except Exception as download_error:
                                if not is_youtube:
                                    raise
                                try:
                                    transcript = fetch_youtube_captions(media_source, language)
                                except Exception as caption_error:
                                    detail = f" Supadata: {supadata_error}" if supadata_error else ""
                                    raise ValueError(
                                        "YouTube audio download and public caption retrieval both failed. "
                                        "YouTube may block requests from this cloud host, or this video may "
                                        "not have accessible captions. Configure SUPADATA_API_KEY for "
                                        "Supadata caption retrieval, upload a recording, or paste a transcript."
                                        + detail
                                    ) from caption_error
                                if not transcript:
                                    raise ValueError(
                                        "YouTube audio download failed and no usable public captions were "
                                        "returned. Please upload audio/video or paste the transcript."
                                    ) from download_error
                                transcript_source = "YouTube captions"
                                logger.info("YouTube caption fallback succeeded")
                                update_step("audio", "done")
                                update_step("transcript", "done")
                            else:
                                update_step("audio", "done")
                                update_step("transcript", "active")
                                transcript = transcribe_all(chunks, language)
                                transcript_source = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
                                update_step("transcript", "done")
            # Cache immediately after transcription so downstream API failures never lose it.
            st.session_state.transcript_cache = {
                "source": source_key,
                "language": language,
                "transcript": transcript,
                "transcript_source": transcript_source,
            }

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(
                transcript, session_id=st.session_state.session_id
            )
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "transcript_source": transcript_source,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
                "language": language,
                "content_source": (
                    "Pasted transcript" if direct_transcript else
                    f"Uploaded file: {Path(uploaded_file.name.replace(chr(92), '/')).name}" if uploaded_file is not None else
                    source.strip()
                ),
                "created": datetime.now().strftime("%a, %d %b %Y"),
            }
            time.sleep(0.4)
            progress_slot.empty()

        except Exception as e:
            for k, _ in STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            progress_slot.markdown(steps_html(st.session_state.pipeline_steps), unsafe_allow_html=True)
            with status_slot.container():
                cached = st.session_state.get("transcript_cache", {})
                if source_key.startswith(("http://", "https://")) and not (
                    cached.get("source") == source_key
                    and cached.get("language") == language
                ):
                    st.error(str(e))
                else:
                    st.error(explain_groq_error(e))
                if cached.get("source") == source_key and cached.get("language") == language:
                    st.info("Your transcript is saved. Click Analyse again to retry without re-transcribing.")

# ─── Results ────────────────────────────────────────────────────────────────────
r = st.session_state.result

if r:
    # Header
    h_left, h_right = st.columns([4, 1.3], vertical_alignment="bottom")
    with h_left:
        st.markdown(
            f'<div class="eyebrow">Session · {r["created"]}</div>'
            f'<div class="page-title">{esc(r["title"])}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Transcript source: {r.get('transcript_source', 'Whisper')}")
    with h_right:
        with st.popover("Export", use_container_width=True, icon=":material/download:"):
            try:
                summary_pdf = build_pdf(r, full_report=False)
                st.download_button(
                    "Download Summary (PDF)", summary_pdf,
                    file_name=make_filename(r["title"], "summary", r["created"]),
                    mime="application/pdf", use_container_width=True,
                )
                full_report_pdf = build_pdf(r, full_report=True)
                st.download_button(
                    "Download Full Report (PDF)", full_report_pdf,
                    file_name=make_filename(r["title"], "full-report", r["created"]),
                    mime="application/pdf", use_container_width=True,
                )
            except RuntimeError as exc:
                st.error(str(exc))

    # Stat tiles
    words = len(r["transcript"].split())
    minutes = max(1, round(words / 150))
    n_actions = count_items(r["action_items"])
    n_decisions = count_items(r["key_decisions"])
    n_questions = count_items(r["open_questions"])

    st.markdown(f"""
    <div class="stats">
      <div class="stat">
        <div class="stat-top"><span class="stat-label">Words transcribed</span>
          <span class="pill pill-accent">{r["language"].capitalize()}</span></div>
        <div class="stat-value">{words:,}</div>
        <div class="stat-foot">About {minutes} min of speech</div>
      </div>
      <div class="stat">
        <div class="stat-top"><span class="stat-label">Action items</span></div>
        <div class="stat-value">{n_actions}</div>
        <div class="stat-foot">Things someone owes</div>
      </div>
      <div class="stat">
        <div class="stat-top"><span class="stat-label">Decisions</span></div>
        <div class="stat-value">{n_decisions}</div>
        <div class="stat-foot">Agreed in the room</div>
      </div>
      <div class="stat">
        <div class="stat-top"><span class="stat-label">Open questions</span></div>
        <div class="stat-value">{n_questions}</div>
        <div class="stat-foot">Still unresolved</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Summary + chat
    col_sum, col_chat = st.columns([3, 2], gap="medium")

    with col_sum:
        with st.container(key="card-summary"):
            st.markdown(card_head("Summary"), unsafe_allow_html=True)
            st.markdown(r["summary"])

    with col_chat:
        with st.container(key="card-chat"):
            st.markdown(card_head("Ask the meeting", "RAG", accent=True), unsafe_allow_html=True)
            chat_box = st.container(height=340, border=False)

            with st.form("chat_form", clear_on_submit=True, border=False):
                q_col, ask_col, clr_col = st.columns([5, 1.3, 1.9], vertical_alignment="bottom")
                user_input = q_col.text_input(
                    "Question", placeholder="Ask a question…",
                    label_visibility="collapsed",
                )
                ask_btn = ask_col.form_submit_button("Ask", type="primary", use_container_width=True)
                clear_btn = clr_col.form_submit_button("Clear", use_container_width=True)

            if clear_btn:
                st.session_state.chat_history = []
            elif ask_btn and user_input.strip():
                if st.session_state.chat_questions >= MAX_CHAT_QUESTIONS_PER_SESSION:
                    st.warning("This session has reached its chat question limit. Please try again later.")
                elif not get_usage_limiter().consume("chat", MAX_CHAT_QUESTIONS_PER_DAY):
                    st.warning("Today's shared chat limit has been reached. Please try again tomorrow.")
                else:
                    st.session_state.chat_questions += 1
                    question = user_input.strip()
                    with chat_box:
                        with st.spinner("Reading the transcript…"):
                            try:
                                answer = ask_question(r["rag_chain"], question)
                            except Exception as e:
                                answer = explain_groq_error(e)
                    st.session_state.chat_history.append({"role": "user", "content": question})
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})

            with chat_box:
                if st.session_state.chat_history:
                    for index, msg in enumerate(st.session_state.chat_history):
                        if msg["role"] == "user":
                            st.markdown(
                                f'<div class="msg user"><span class="who">You</span>'
                                f'<div class="bubble">{esc(msg["content"])}</div></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            with st.container(key=f"chat-answer-{index}"):
                                st.markdown('<span class="who">Gist</span>', unsafe_allow_html=True)
                                st.markdown(msg["content"])
                else:
                    st.markdown(
                        '<div class="chat-empty">Ask anything about this meeting.<br>'
                        'Try <b>“Who owns the next step?”</b></div>',
                        unsafe_allow_html=True,
                    )

    # Action items / decisions / questions
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, key, label, n in [
        (c1, "action_items", "Action items", n_actions),
        (c2, "key_decisions", "Key decisions", n_decisions),
        (c3, "open_questions", "Open questions", n_questions),
    ]:
        with col:
            with st.container(key=f"card-{key}"):
                st.markdown(card_head(label, str(n) if n else ""), unsafe_allow_html=True)
                st.markdown(r[key])

    # Transcript
    with st.container(key="card-transcript"):
        st.markdown(card_head("Full transcript", f"{words:,} words"), unsafe_allow_html=True)
        with st.container(height=300, border=False):
            st.markdown(f'<div class="transcript">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div class="empty">
      <span class="pill pill-accent">Meeting intelligence</span>
      <h2>Paste a recording. Get the gist.</h2>
      <p class="lead">Drop a YouTube link or a local file path in the bar above, pick a language, and hit Analyse.</p>
      <div class="how">
        <div><div class="n">01</div><div class="t">Transcribe</div>
          <div class="d">The audio becomes a full, searchable transcript, in English or Hinglish.</div></div>
        <div><div class="n">02</div><div class="t">Summarize</div>
          <div class="d">A summary plus action items, decisions and open questions, pulled out for you.</div></div>
        <div><div class="n">03</div><div class="t">Ask</div>
          <div class="d">Chat with the meeting to find exactly who said what, and when.</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)
