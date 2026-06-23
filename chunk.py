"""Strategy 2: fixed-size word windows. Splits every doc into N-word chunks so
retrieval can match a passage, not a whole document. But a hard word count can
cut sentences and ideas in half."""
from __future__ import annotations
import json, sys, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS = pathlib.Path("sample-docs.json")
MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 3
CHUNK_WORDS = 60

def chunk(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]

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
