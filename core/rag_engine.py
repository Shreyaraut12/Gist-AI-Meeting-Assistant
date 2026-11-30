"""Transcript-grounded RAG with a complete-context path for short meetings."""
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from core.llm import get_llm
from core.vector_store import build_vector_store, load_vector_store


# A deliberately conservative text budget. Even with dense multilingual tokenization,
# this keeps short-meeting context well inside the configured model's 131k-token window.
MAX_FULL_TRANSCRIPT_CHARS = 12_000
MAX_RETRIEVAL_CONTEXT_CHARS = 16_000
RETRIEVAL_K = 8

RAG_SYSTEM_PROMPT = """You are Gist, a careful meeting assistant. Use only the meeting transcript context below as evidence.

Answer every part of the question that the context supports. For compound questions, check the context for each requested detail before answering. If one detail is missing, give the supported details and mark only that detail as “Not specified in the transcript.” If the transcript does not contain the requested information at all, say: “I could not find this information in the meeting transcript.”

Never infer names, owners, dates, tasks, decisions, or answers from general knowledge. Preserve the transcript's wording for technical terms; if a term looks unusual or possibly mis-transcribed, quote it as written and flag the uncertainty instead of silently correcting it. When the user requests a table, return a Markdown table with one row per supported item and separate columns for the requested fields. Keep lists and tables complete but concise.

Meeting transcript context:
{context}"""


def _is_compound_assignment_question(question: str) -> bool:
    task = re.search(r"\b(task|action item|assigned|assignment|to.?do)\w*\b", question, re.I)
    owner = re.search(r"\b(owner|responsible|assignee|assigned to|who|person|each)\b", question, re.I)
    deadline = re.search(r"\b(deadline|due|date|when|timeline)\w*\b", question, re.I)
    return bool(task and owner and deadline)


def retrieve_long_transcript_context(
    vector_store, question: str, top_k: int = RETRIEVAL_K
) -> str:
    """Retrieve broad evidence for long transcripts, with facets for compound asks."""
    queries = [question]
    if _is_compound_assignment_question(question):
        # These are deterministic embedding searches, not extra LLM/API calls.
        queries.extend([
            "assigned meeting tasks and action items",
            "who owns each task and who is responsible",
            "deadlines due dates and timing for each task",
        ])

    query_results = []
    for query_index, query in enumerate(queries):
        k = top_k if query_index == 0 else max(1, min(3, top_k // 2))
        query_results.append(vector_store.similarity_search(query, k=k))

    # Interleave query facets so the context budget cannot be filled entirely by
    # the original broad query before owner or deadline evidence is considered.
    unique_docs = {}
    for rank in range(max((len(result) for result in query_results), default=0)):
        for results in query_results:
            if rank >= len(results):
                continue
            doc = results[rank]
            key = doc.metadata.get("chunk_index", doc.page_content)
            unique_docs.setdefault(key, doc)

    # Keep high-ranked docs first while enforcing the total prompt budget, then
    # restore transcript order for readability and chronology.
    ranked_docs = list(unique_docs.values())
    used_chars = 0
    selected_docs = []
    for doc in ranked_docs:
        text = doc.page_content.strip()
        if not text:
            continue
        extra = len(text) + (2 if selected_docs else 0)
        if used_chars + extra > MAX_RETRIEVAL_CONTEXT_CHARS:
            remaining = MAX_RETRIEVAL_CONTEXT_CHARS - used_chars
            if remaining > 250:
                selected_docs.append((doc.metadata.get("chunk_index", 0), text[:remaining]))
            break
        selected_docs.append((doc.metadata.get("chunk_index", 0), text))
        used_chars += extra
    selected_docs.sort(key=lambda item: item[0])
    return "\n\n".join(text for _, text in selected_docs)


def _make_rag_chain(context_runnable, llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return (
        {"context": context_runnable, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def build_rag_chain(
    transcript: str,
    session_id: str = "local",
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
    top_k: int = RETRIEVAL_K,
    force_retrieval: bool = False,
    context_callback=None,
):
    llm = get_llm()
    if len(transcript) <= MAX_FULL_TRANSCRIPT_CHARS and not force_retrieval:
        # Short meetings fit safely as a whole, avoiding chunk-boundary omissions.
        def full_context(question):
            if context_callback:
                context_callback(transcript, 0.0)
            return transcript

        return _make_rag_chain(RunnableLambda(full_context), llm)

    vector_store = build_vector_store(
        transcript,
        session_id=session_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    def retrieve(question):
        import time

        started = time.perf_counter()
        retrieved = retrieve_long_transcript_context(vector_store, question, top_k=top_k)
        elapsed = time.perf_counter() - started
        if context_callback:
            context_callback(retrieved, elapsed)
        return retrieved

    context = RunnableLambda(retrieve)
    return _make_rag_chain(context, llm)


def load_rag_chain(session_id: str = "local"):
    vector_store = load_vector_store(session_id=session_id)
    llm = get_llm()
    context = RunnableLambda(
        lambda question: retrieve_long_transcript_context(vector_store, question)
    )
    return _make_rag_chain(context, llm)


def ask_question(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)
