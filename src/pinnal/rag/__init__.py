"""Parameter-citation retrieval (RAG without generation).

The pieces:
  corpus.py     PDFs listed in corpus/manifest.json -> page-bounded text chunks
  embed.py      local embeddings through Ollama (nomic-embed-text), plus a test double
  index.py      hybrid search: BM25 for exact terms and numbers, cosine for paraphrase,
                fused by reciprocal rank
  verify.py     the gate: a citation stands only if its quote is in the chunk and its
                number is in the quote, and number x factor equals the parameter value
  citations.py  params/citations.csv -> verified citations joined to fabric parameters

No LLM is involved anywhere here. Retrieval proposes passages, a person writes the
citation row, and verify.py accepts or rejects it deterministically (hard rule 1).
Retrieved text is untrusted: it is only ever displayed as plain text, never executed,
rendered as HTML or fed into a prompt.
"""
