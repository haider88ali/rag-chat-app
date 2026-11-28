from pathlib import Path

import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

# The rag-chat-app folder. Building paths from the file's own location
# means we get ONE database (and find .env) no matter where the
# command is run from.
BASE_DIR = Path(__file__).resolve().parent.parent

# Vercel's filesystem is read-only except /tmp (which is ephemeral).
DATA_DIR = Path("/tmp") if os.getenv("VERCEL") else BASE_DIR

# Load OPENAI_API_KEY from rag-chat-app/.env
load_dotenv(BASE_DIR / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
COLLECTION_NAME = "documents"
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # characters shared between neighbouring chunks

client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(DATA_DIR / "chroma_db"))


def get_collection():
    # We always provide our own embeddings, so no default embedding
    # function is needed (and nothing gets downloaded).
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
