import ipaddress
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader

from backend import search
from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, get_collection
from backend.embeddings import embed

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".markdown")
MAX_URL_MB = 10


def _clean(text):
    # split() + join(" ") collapses newlines and repeated spaces
    return " ".join(text.split())


# --------------------------------------------------
# 1. Readers: each returns [(page_number, text), ...].
#    Formats without real pages (DOCX, TXT, MD, web) are
#    returned as a single "page" 1.
# --------------------------------------------------

def read_pdf(path):
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            pages.append((page_number, text))

    return pages


def read_docx(path):
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    # tables are not part of doc.paragraphs
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    text = _clean("\n".join(parts))
    return [(1, text)] if text else []


def read_text(path):
    text = _clean(Path(path).read_text(encoding="utf-8", errors="replace"))
    return [(1, text)] if text else []


def read_url(url):
    _check_public_url(url)

    response = requests.get(
        url,
        timeout=20,
        stream=True,
        headers={"User-Agent": "rag-chat-app/1.0"},
    )
    response.raise_for_status()

    content = response.raw.read(MAX_URL_MB * 1024 * 1024 + 1, decode_content=True)
    if len(content) > MAX_URL_MB * 1024 * 1024:
        raise ValueError(f"Page is larger than {MAX_URL_MB} MB.")

    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    text = _clean(soup.get_text(separator=" "))
    return [(1, text)] if text else []


def _check_public_url(url):
    """Only http(s) URLs that point at the public internet (blocks SSRF)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a full http:// or https:// URL.")

    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror:
        raise ValueError(f"Could not resolve host: {parsed.hostname}")

    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("URLs pointing to private or local addresses are not allowed.")


def read_document(path):
    """Pick the right reader from the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".docx":
        return read_docx(path)
    if suffix in (".txt", ".md", ".markdown"):
        return read_text(path)
    raise ValueError(f"Unsupported file type: {suffix or 'none'}")


# --------------------------------------------------
# 2. Chunking: sliding window with overlap.
#    Chunks end at a space so words are not cut in half.
# --------------------------------------------------

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


# --------------------------------------------------
# 3. Ingest: PDF -> chunks -> embeddings -> ChromaDB
# --------------------------------------------------

def ingest_file(path, source_name=None):
    """Store a PDF/DOCX/TXT/MD file. Returns the number of chunks stored."""
    return _store(read_document(path), source_name or Path(path).name)


def ingest_url(url):
    """Fetch a web page and store its text. Returns the number of chunks."""
    return _store(read_url(url), url)


# kept so existing callers keep working
ingest_pdf = ingest_file


def _store(pages, source):
    ids, texts, metadatas = [], [], []

    for page_number, page_text in pages:
        for index, chunk in enumerate(chunk_text(page_text)):
            ids.append(f"{source}-p{page_number}-c{index}")
            texts.append(chunk)
            metadatas.append({
                "source": source,
                "page": page_number,
                "chunk_index": index,
            })

    if not texts:
        return 0

    # upsert: ingesting the same file again updates, never duplicates
    get_collection().upsert(
        ids=ids,
        documents=texts,
        embeddings=embed(texts),
        metadatas=metadatas,
    )

    # The BM25 keyword index was built from the OLD chunks. Drop it so
    # the next search rebuilds it with the new ones.
    search.reset_index()

    return len(texts)


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/nimbusdb_handbook.pdf"
    if pdf_path.startswith(("http://", "https://")):
        count = ingest_url(pdf_path)
    else:
        count = ingest_file(pdf_path)
    print(f"Ingested {count} chunks from {pdf_path}")
    print(f"Collection now holds {get_collection().count()} chunks")
