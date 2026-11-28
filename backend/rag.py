import json
import re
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
# CHECK CITATIONS: don't trust the model's [n] markers.
# Remove markers that point to no real chunk, and work out
# which chunks the answer really cited.
# --------------------------------------------------

CITATION = re.compile(r"\[(\d+)\]")


def check_citations(text, chunk_count):
    """Returns (cleaned_text, cited_numbers, invalid_numbers)."""
    cited, invalid = set(), set()

    def keep_valid(match):
        number = int(match.group(1))
        if 1 <= number <= chunk_count:
            cited.add(number)
            return match.group(0)
        invalid.add(number)
        return ""                      # drop the fake citation

    cleaned = CITATION.sub(keep_valid, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)              # tidy double spaces
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)   # tidy "word ."
    return cleaned, sorted(cited), sorted(invalid)


# --------------------------------------------------
# VERIFY CLAIMS: does each cited chunk really support the
# sentence that cites it?
#   Step 2: free check - numbers and codes in the sentence
#           must appear in the cited chunk(s).
#   Step 3: judge call - a separate LLM call (temperature 0)
#           decides if the chunk supports the claim.
# --------------------------------------------------

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def hard_tokens(sentence):
    """Facts that must be present verbatim: numbers and codes like ERR_4021."""
    sentence = CITATION.sub("", sentence).lower()
    numbers = re.findall(r"\d[\d,.]*\d|\d", sentence)
    codes = re.findall(r"\b\w*[_\d]\w*\b", sentence)
    return {t.strip(".,") for t in numbers + codes if t.strip(".,")}


def missing_facts(sentence, evidence):
    evidence = evidence.lower()
    return sorted(t for t in hard_tokens(sentence) if t not in evidence)


def judge_support(claims, chunks):
    """Returns one True/False/None per claim (None = could not be checked)."""
    if not claims:
        return []

    items = [
        {
            "id": i,
            "claim": CITATION.sub("", c["sentence"]).strip(),
            "evidence": " ".join(chunks[n - 1]["text"] for n in c["citations"]),
        }
        for i, c in enumerate(claims)
    ]
    prompt = (
        "You are a strict fact checker. For each item decide whether the EVIDENCE "
        "directly supports the CLAIM. Answer supported=false if the claim adds "
        "details, numbers or conclusions the evidence does not state.\n"
        'Reply with JSON only: {"results": [{"id": 0, "supported": true}]}\n\n'
        f"{json.dumps(items)}"
    )

    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        results = json.loads(response.choices[0].message.content)["results"]
        verdicts = {r["id"]: bool(r["supported"]) for r in results}
        return [verdicts.get(i) for i in range(len(claims))]
    except Exception:
        return [None] * len(claims)


def verify_claims(text, chunks):
    claims, uncited = [], []

    for sentence in split_sentences(text):
        numbers = sorted({int(n) for n in CITATION.findall(sentence)})
        if numbers:
            claims.append({"sentence": sentence, "citations": numbers})
        elif len(sentence.split()) > 4:
            uncited.append(sentence)

    # Step 2: cheap fact check
    for claim in claims:
        evidence = " ".join(chunks[n - 1]["text"] for n in claim["citations"])
        claim["missing"] = missing_facts(claim["sentence"], evidence)

    # Step 3: judge only the claims that passed step 2
    to_judge = [c for c in claims if not c["missing"]]
    for claim, verdict in zip(to_judge, judge_support(to_judge, chunks)):
        claim["supported"] = verdict
    for claim in claims:
        if claim["missing"]:
            claim["supported"] = False

    return {
        "claims": claims,
        "uncited": uncited,
        "all_supported": bool(claims) and all(c["supported"] is True for c in claims),
    }


# --------------------------------------------------
# RETRIEVE + AUGMENT + GENERATE
# Returns a dict, because the API will send it back as JSON.
# --------------------------------------------------

def answer(question, top_k=5, source=None):
    chunks = hybrid_retrieve(question, top_k, source=source)

    # Nothing stored yet: don't call the LLM with an empty context
    if not chunks:
        return {"answer": NO_ANSWER, "sources": []}

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        temperature=0,
    )

    text, cited, invalid = check_citations(response.choices[0].message.content, len(chunks))

    # Number every chunk and flag the ones the answer really cited
    sources = [
        {**chunk, "id": i, "cited": i in cited}
        for i, chunk in enumerate(chunks, start=1)
    ]

    return {
        "answer": text,
        "sources": sources,
        "invalid_citations": invalid,
        # An "I don't know" answer makes no claims, so there is nothing to verify
        "verification": None if NO_ANSWER in text else verify_claims(text, chunks),
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What does ERR_4021 mean?"
    result = answer(question)

    print(f"Question: {question}\n")
    print(f"Answer: {result['answer']}\n")
    for s in result["sources"]:
        mark = "cited" if s.get("cited") else "not cited"
        print(f"  [{s['id']}] {s['source']} p.{s['page']} (score {s['score']}, {mark})")
    v = result.get("verification")
    if v:
        for c in v["claims"]:
            print(f"  claim supported={c['supported']} missing={c['missing']}: {c['sentence']}")
    if result.get("invalid_citations"):
        print(f"\nRemoved invalid citations: {result['invalid_citations']}")
