"""Small in-memory daily request cap for public demo deployments."""
from datetime import datetime, timezone
from threading import Lock

import streamlit as st


class DailyUsageLimiter:
    def __init__(self) -> None:
        self._lock = Lock()
        self._day = datetime.now(timezone.utc).date()
        self._counts = {"analysis": 0, "chat": 0, "supadata": 0}

    def consume(self, category: str, limit: int) -> bool:
        with self._lock:
            today = datetime.now(timezone.utc).date()
            if today != self._day:
                self._day = today
                self._counts = {"analysis": 0, "chat": 0, "supadata": 0}
            if self._counts.get(category, 0) >= limit:
                return False
            self._counts[category] = self._counts.get(category, 0) + 1
            return True


@st.cache_resource
def get_usage_limiter() -> DailyUsageLimiter:
    """Share one thread-safe daily cap across sessions in this app process."""
    return DailyUsageLimiter()
