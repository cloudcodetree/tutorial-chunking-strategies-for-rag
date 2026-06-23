# Chunking Strategies for RAG

Companion code for [cloudcodetree.com/tutorials/chunking-strategies-for-rag](https://cloudcodetree.com/tutorials/chunking-strategies-for-rag/).

Chunking — how you split documents into retrieval units — is the single biggest
lever on RAG quality. This repo compares three strategies on the same corpus and
the same query so you can *see* the difference.

```bash
git clone https://github.com/cloudcodetree/tutorial-chunking-strategies-for-rag && cd tutorial-chunking-strategies-for-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git checkout step-01     # then step-02, step-03
python chunk.py "how big should a chunk be?"
```

## Steps (and what each adds)

| Step | Strategy | See the diff |
|---|---|---|
| `step-01` | Whole-document "chunks" (one per doc) — coarse | — |
| `step-02` | Fixed-size word windows | [step-01…step-02](https://github.com/cloudcodetree/tutorial-chunking-strategies-for-rag/compare/step-01...step-02) |
| `step-03` | Paragraph-aware windows with overlap (recommended) | [step-02…step-03](https://github.com/cloudcodetree/tutorial-chunking-strategies-for-rag/compare/step-02...step-03) |

`main` is the finished version.
