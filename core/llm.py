"""Shared Groq chat model configuration."""
from langchain_groq import ChatGroq
from core.settings import get_setting


MODEL_NAME = "openai/gpt-oss-20b"


def get_llm(temperature: float = 0.3) -> ChatGroq:
    """Create the configured Groq model, failing early when no key is set."""
    api_key = get_setting("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the project's .env file and restart the app."
        )
    return ChatGroq(model=MODEL_NAME, groq_api_key=api_key, temperature=temperature)


def explain_groq_error(error: Exception) -> str:
    """Return a beginner-friendly explanation for common Groq API failures."""
    message = str(error).lower()
    if any(term in message for term in ("401", "invalid api key", "authentication")):
        return "Groq rejected the API key. Check GROQ_API_KEY in .env."
    if any(term in message for term in ("429", "rate limit", "rate_limit")):
        return "Groq rate limit reached. Wait briefly, then retry the analysis."
    if any(term in message for term in ("413", "token", "context length", "context_length", "too large")):
        return "The request exceeded Groq's token or context limit. Try a shorter transcript."
    return str(error)
