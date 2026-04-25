# explore_chunks.py  (racine du projet)

from src.embeddings.embedder import load_embedding_model
from src.embeddings.store    import get_vectorstore
from collections import defaultdict
from pathlib import Path

embedding_model = load_embedding_model()
vectorstore     = get_vectorstore(embedding_model)
collection      = vectorstore._collection

all_data  = collection.get(include=["documents", "metadatas"])
documents = all_data["documents"]
metadatas = all_data["metadatas"]

total = len(documents)

grouped = defaultdict(list)
for doc, meta in zip(documents, metadatas):
    key = (
        meta.get("source", "?"),
        meta.get("title", "?"),
        meta.get("doc_type", "?"),
    )
    grouped[key].append(doc)

output_path = Path("data/chunks_explorer.txt")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    f.write(f"Total chunks : {total}\n")
    f.write("="*80 + "\n")

    for (source, title, doc_type), chunks in sorted(grouped.items()):
        f.write(f"\n{'─'*80}\n")
        f.write(f"SOURCE   : {source}\n")
        f.write(f"TITRE    : {title}\n")
        f.write(f"TYPE     : {doc_type}\n")
        f.write(f"CHUNKS   : {len(chunks)}\n")
        f.write(f"{'─'*80}\n")
        for i, chunk in enumerate(chunks, 1):
            f.write(f"\n  [{i}] ({len(chunk)} chars)\n")
            f.write(f"  {chunk.strip()}\n")

print(f"Saved → {output_path.resolve()}")