import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "team_assistant")
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma")

CHROMA_HOST = os.getenv("CHROMA_HOST") or None
CHROMA_PORT = (
    int(os.getenv("CHROMA_PORT", "8000")) if os.getenv("CHROMA_PORT") else None
)
CHROMA_SSL = os.getenv("CHROMA_SSL", "false").lower() in {"1", "true", "yes"}

CHROMA_API_KEY = os.getenv("CHROMA_API_KEY") or None
CHROMA_TENANT = os.getenv("CHROMA_TENANT") or None
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE", "default_database")

BOT_TOKEN = os.getenv("BOT_TOKEN")
BOT_BASE_URL = os.getenv("BOT_BASE_URL") or None
BOT_BASE_FILE_URL = os.getenv("BOT_BASE_FILE_URL") or None

if not OPENAI_API_KEY:
    msg = "OPENAI_API_KEY не задан в .env"
    raise ValueError(msg)

if not OPENAI_BASE_URL:
    msg = "OPENAI_BASE_URL не задан в .env"
    raise ValueError(msg)

if not BOT_TOKEN:
    msg = "BOT_TOKEN не задан в .env"
    raise ValueError(msg)
