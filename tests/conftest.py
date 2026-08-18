"""Force mock mode for the whole test session, regardless of the developer's
shell environment — the suite must be green with zero network access and
zero API keys. This must execute before any `src.*` module is first
imported, so it lives at conftest module scope (pytest imports conftest.py
before collecting test modules)."""
import os

os.environ["AUTORAG_FORCE_MOCK"] = "1"
