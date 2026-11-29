"""Configuration lookup shared by local runs and Streamlit Community Cloud."""
import os

from dotenv import load_dotenv


def get_setting(name: str, default: str | None = None) -> str | None:
    """Read an environment variable, then Streamlit secrets, then a default."""
    load_dotenv()
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:
        # Local runs without a secrets.toml raise when st.secrets is accessed.
        value = None
    return value or default
