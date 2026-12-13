"""Central configuration, read from environment variables (or a .env file)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = DATA_DIR / "pdfs"

# Sansad eLibrary runs DSpace 7, which exposes a public REST API.
API_BASE = os.getenv("SANSAD_API_BASE", "https://elibrary.sansad.in/server/api")

# Be polite to a government server: one request per REQUEST_DELAY seconds.
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "1.0"))
PAGE_SIZE = int(os.getenv("PAGE_SIZE", "100"))

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://parliament:parliament@localhost:5432/parliament"
)

# The two "Debate by Titles and Members" sub-collections.
CATEGORY_DEBATES = "Part 2(Other than Questions And Answers)"
CATEGORY_QUESTIONS = "Part 1(Questions And Answers)"
