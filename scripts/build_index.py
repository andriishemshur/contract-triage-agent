"""Read the report PDFs, split them into chunks and store their embeddings in Chroma.

    python scripts/fetch_reports.py   # once: download the PDFs
    python scripts/build_index.py     # after every change of chunking or model in rag.yaml
"""

import time
from collections import Counter

from triage.rag import RagConfig, build_index, load_chunks

if __name__ == "__main__":
    cfg = RagConfig.load()
    start = time.time()
    chunks = load_chunks(cfg)
    print(f"{len(chunks)} chunks: {dict(Counter(c.report for c in chunks))}")
    build_index(cfg, chunks)
    print(f"index written to {cfg.index_dir} in {time.time() - start:.0f} s")
