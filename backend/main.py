import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.config import DATA_DIR
from backend.ingest import SUPPORTED_EXTENSIONS, ingest_file, ingest_url
from backend.rag import answer
from backend.search import list_sources

app = FastAPI(title="RAG Chat API")

UPLOAD_DIR = DATA_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = 20


# --------------------------------------------------
# Request body for /ask. FastAPI validates it for us:
# a missing "question" automatically returns a 422 error.
# --------------------------------------------------

class AskRequest(BaseModel):
    question: str
    source: str | None = None    # restrict the search to ONE document
    top_k: int = Field(default=3, ge=1, le=20)


class UrlRequest(BaseModel):
    url: str


# --------------------------------------------------
# GET /health: is the server running?
# --------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


# --------------------------------------------------
# GET /documents: which PDFs can be asked about?
# --------------------------------------------------

@app.get("/documents")
def documents():
    return {"documents": list_sources()}


# --------------------------------------------------
# POST /upload: save the PDF, then chunk + embed + store it.
# These are plain "def" (not "async def") on purpose: the
# OpenAI calls block, so FastAPI runs them in a worker thread
# instead of freezing the whole server.
# --------------------------------------------------

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    # Path(...).name drops any folders, so "../../x.pdf" can't escape
    filename = Path(file.filename or "").name

    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Use one of: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    destination = UPLOAD_DIR / filename
    with destination.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    if destination.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        destination.unlink()
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")

    try:
        chunks = ingest_file(str(destination), source_name=filename)
    except Exception as error:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not read this file: {error}")

    if chunks == 0:
        raise HTTPException(
            status_code=422,
            detail="No text found in this file. A PDF may be a scanned image.",
        )

    return {"filename": filename, "chunks": chunks}


# --------------------------------------------------
# POST /ingest-url: fetch a web page and store its text
# --------------------------------------------------

@app.post("/ingest-url")
def ingest_from_url(request: UrlRequest):
    url = request.url.strip()

    try:
        chunks = ingest_url(url)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not fetch this URL: {error}")

    if chunks == 0:
        raise HTTPException(status_code=422, detail="No readable text found at this URL.")

    return {"filename": url, "chunks": chunks}


# --------------------------------------------------
# POST /ask: the RAG pipeline
# --------------------------------------------------

@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    return answer(question, top_k=request.top_k, source=request.source)
