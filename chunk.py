"""Strategy 3: paragraph-aware windows with overlap. Respect paragraph
boundaries (split on blank lines), pack them up to a word budget, and carry one
paragraph of overlap so an idea spanning a boundary stays whole in a chunk.
This is the sensible default for prose."""
from __future__ import annotations
import json, sys, pathlib, re
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS = pathlib.Path("sample-docs.json")
MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 3
TARGET_WORDS = 60

def chunk(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, count = [], [], 0
    for para in paras:
        w = len(para.split())
        if count + w > TARGET_WORDS and cur:
            chunks.append(" ".join(cur)); cur = cur[-1:]; count = len(cur[0].split())
        cur.append(para); count += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks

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
