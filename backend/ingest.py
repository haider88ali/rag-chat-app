import sys
from pathlib import Path

from pypdf import PdfReader

from backend import search
from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, get_collection
from backend.embeddings import embed


# --------------------------------------------------
# 1. Read the PDF: one cleaned text block per page
# --------------------------------------------------

def read_pdf(path):
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        # split() + join(" ") collapses newlines and repeated spaces
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((page_number, text))

    return pages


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

        # Don't start the next chunk in the middle of a word:
        # move forward to the character after the next space.
        if start < len(text) and text[start - 1] != " ":
            next_space = text.find(" ", start, end)
            if next_space != -1:
                start = next_space + 1

    return chunks


# --------------------------------------------------
# 3. Ingest: PDF -> chunks -> embeddings -> ChromaDB
# --------------------------------------------------

def ingest_pdf(path, source_name=None):
    """Store a PDF in ChromaDB. Returns the number of chunks stored."""
    source = source_name or Path(path).name

    ids, texts, metadatas = [], [], []

    for page_number, page_text in read_pdf(path):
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

    # Remove this document's old chunks first, so a re-upload that now
    # produces fewer chunks doesn't leave stale ones behind.
    collection = get_collection()
    collection.delete(where={"source": source})

    collection.upsert(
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
    count = ingest_pdf(pdf_path)
    print(f"Ingested {count} chunks from {pdf_path}")
    print(f"Collection now holds {get_collection().count()} chunks")
