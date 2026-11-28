import sys

from backend.config import CHAT_MODEL, client
from backend.search import hybrid_retrieve

NO_ANSWER = "I don't know based on the provided documents."


# --------------------------------------------------
# AUGMENT: put the retrieved chunks into the prompt
# --------------------------------------------------

def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i}] ({c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )

    return (
        "Answer the question using ONLY the context below.\n"
        "Cite the sources you used like [1] or [2].\n"
        f"If the context does not contain the answer, say \"{NO_ANSWER}\"\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )


# --------------------------------------------------
# RETRIEVE + AUGMENT + GENERATE
# Returns a dict, because the API will send it back as JSON.
# --------------------------------------------------

def answer(question, top_k=3, source=None):
    chunks = hybrid_retrieve(question, top_k, source=source)

    # Nothing stored yet: don't call the LLM with an empty context
    if not chunks:
        return {"answer": NO_ANSWER, "sources": []}

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        temperature=0,
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": chunks,
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What does ERR_4021 mean?"
    result = answer(question)

    print(f"Question: {question}\n")
    print(f"Answer: {result['answer']}\n")
    for i, s in enumerate(result["sources"], start=1):
        print(f"  [{i}] {s['source']} p.{s['page']} (score {s['score']})")
