import re

from rank_bm25 import BM25Okapi

from backend.config import get_collection
from backend.embeddings import embed

# --------------------------------------------------
# BM25 index cache.
# Building the index means reading every chunk, so we build it
# once and reuse it. ingest.py calls reset_index() after new
# documents are stored, so the next search rebuilds it.
# --------------------------------------------------

_index = None


def reset_index():
    global _index
    _index = None


def _get_index():
    global _index

    if _index is None:
        stored = get_collection().get(include=["documents", "metadatas"])
        docs = stored["documents"]

        _index = {
            "ids": stored["ids"],
            "docs": docs,
            "metadatas": stored["metadatas"],
            "bm25": BM25Okapi([tokenize(d) for d in docs]) if docs else None,
        }

    return _index


# --------------------------------------------------
# Tokenizer. \w+ keeps letters, digits and underscores,
# so "ERR_4021" stays ONE token and can be matched exactly.
# --------------------------------------------------

# Very common words carry no signal for keyword matching
STOP_WORDS = set(
    "a an the is are was were be been do does did how what which who whom why "
    "when where of to in on for with and or as at by from it its this that these "
    "those can could should would will i you we they about into than then so".split()
)


def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP_WORDS]


# --------------------------------------------------
# Keyword ranking (BM25): returns chunk ids, best first
# --------------------------------------------------

def bm25_rank(question, n=10, source=None):
    index = _get_index()
    if index["bm25"] is None:
        return []

    scores = index["bm25"].get_scores(tokenize(question))
    order = sorted(range(len(index["ids"])), key=lambda i: scores[i], reverse=True)

    # A score of 0 means "no query word in this chunk": not a keyword match
    order = [i for i in order if scores[i] > 0]

    # Only keep chunks from the chosen document (if one was chosen)
    if source:
        order = [i for i in order if index["metadatas"][i]["source"] == source]

    return [index["ids"][i] for i in order[:n]]


# --------------------------------------------------
# Vector ranking (meaning): returns chunk ids, best first
# --------------------------------------------------

def vector_rank(question, n=10, source=None):
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.query(
        query_embeddings=embed([question]),
        n_results=n,
        where={"source": source} if source else None,   # filter by document
    )
    return result["ids"][0]


# --------------------------------------------------
# Reciprocal Rank Fusion: merge ranked lists.
# Each chunk earns 1 / (k + rank) from every list it is in.
# Returns [(chunk_id, score), ...], best first.
# --------------------------------------------------

def rrf(rank_lists, k=60):
    scores = {}

    for ranked in rank_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# --------------------------------------------------
# Hybrid retrieval: what the RAG pipeline calls
# --------------------------------------------------

def list_sources():
    """Names of all documents stored so far."""
    return sorted({m["source"] for m in _get_index()["metadatas"]})


def hybrid_retrieve(question, top_k=5, source=None):
    index = _get_index()
    position = {chunk_id: i for i, chunk_id in enumerate(index["ids"])}

    fused = rrf([
        vector_rank(question, source=source),
        bm25_rank(question, source=source),
    ])

    results = []
    for chunk_id, score in fused[:top_k]:
        i = position[chunk_id]
        results.append({
            "text": index["docs"][i],
            "source": index["metadatas"][i]["source"],
            "page": index["metadatas"][i]["page"],
            "score": round(score, 4),
        })

    return results
