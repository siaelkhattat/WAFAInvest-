# inspect_chroma.py  (racine du projet)

from src.embeddings.embedder import load_embedding_model
from src.embeddings.store    import get_vectorstore, collection_stats

embedding_model = load_embedding_model()
vectorstore     = get_vectorstore(embedding_model)

# Stats globales
stats = collection_stats(vectorstore)
print(f"Total chunks : {stats['total_chunks']}")
print(f"Par source   : {stats['by_source']}")
print(f"Par doc_type : {stats['by_doc_type']}")

# Afficher tous les chunks des fiches produits Attijari Gold
print("\n=== CHUNKS Attijari Gold ===")
results = vectorstore._collection.get(
    where={"source": {"$eq": "attijari"}},
    include=["documents", "metadatas"]
)

for doc, meta in zip(results["documents"], results["metadatas"]):
    if "gold" in meta.get("title", "").lower() or "gold" in doc.lower():
        print(f"\nTitle : {meta.get('title','?')}")
        print(f"Type  : {meta.get('doc_type','?')}")
        print(f"Chars : {len(doc)}")
        print(f"Texte : {doc[:200]}...")