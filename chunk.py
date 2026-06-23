"""Strategy 1: no real chunking — each document is one chunk. Simplest, but a
long doc becomes one big vector, so retrieval is coarse: you match the whole
document, not the specific passage that answers the question."""
from __future__ import annotations
import json, sys, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS = pathlib.Path("sample-docs.json")
MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 3

def chunk(text: str) -> list[str]:
    return [text]                       # whole document = one chunk

def main():
    question = " ".join(sys.argv[1:]) or input("Ask: ")
    model = SentenceTransformer(MODEL)
    docs = json.loads(DOCS.read_text())
    items = [(c, d["title"]) for d in docs for c in chunk(d["text"])]
    texts = [c for c, _ in items]

    emb = model.encode(texts, normalize_embeddings=True)
    q = model.encode(question, normalize_embeddings=True)
    scores = emb @ q
    print(f"{len(items)} chunks. Top matches:")
    for i in np.argsort(scores)[::-1][:TOP_K]:
        print(f"[{scores[i]:.3f}] {items[i][1]}: {texts[i][:70].strip()}…")

if __name__ == "__main__":
    main()
