from backend.config import EMBEDDING_MODEL, client


# Always takes a LIST of texts and returns a list of vectors.
# It lives in its own file because both ingest.py (storing chunks)
# and search.py (embedding the question) need it. If one imported it
# from the other, they would import each other in a circle.
def embed(texts):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]
