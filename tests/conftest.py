"""Force mock mode for the whole test session, regardless of the developer's
shell environment — the suite must be green with zero network access and
zero API keys. This must execute before any `src.*` module is first
imported, so it lives at conftest module scope (pytest imports conftest.py
before collecting test modules).

Every var below matters independently: each controls a different tool's
network-vs-mock decision. Setting them here (before `src.config` ever calls
`load_dotenv()`) means python-dotenv's default `override=False` leaves them
alone even if the developer's own `.env` sets real values for local use —
without this, a real `.env` on disk would make the test suite silently start
making live network calls (this happened once already, with
AUTORAG_DATA_SOURCE; see the SEC EDGAR tool's test failures it caused —
every new toggle gets the same treatment from day one, not as an
afterthought)."""
import os

os.environ["AUTORAG_FORCE_MOCK"] = "1"
os.environ["AUTORAG_DATA_SOURCE"] = "mock"
os.environ["AUTORAG_INTERNATIONAL_DATA_SOURCE"] = "none"
os.environ["AUTORAG_WEB_SEARCH_SOURCE"] = "mock"
