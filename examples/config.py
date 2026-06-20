import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

HF_API_TOKEN = os.getenv("HF_API_TOKEN")

if not OPENAI_API_KEY:
    msg = "OPENAI_API_KEY не задан в .env"
    raise ValueError(msg)

if not HF_API_TOKEN:
    msg = "HF_API_TOKEN не задан в .env"
    raise ValueError(msg)
