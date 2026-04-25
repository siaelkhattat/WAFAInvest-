# src/pipeline.py

from pathlib import Path
from langchain_core.documents import Document

from .ingestion.loaders      import load_json_scrapped, load_pdfs_from_docs, RawPage
from .ingestion.classifiers  import infer_doc_type
from .ingestion.cleaners     import clean_page, reconstruct_title
from .ingestion.chunkers     import chunk_page
from .embeddings.embedder    import load_embedding_model
from .embeddings.store       import insert_documents, collection_stats


def process_pages(pages: list[RawPage]) -> list[Document]:
    all_docs = []
    for page in pages:
        page.doc_type = infer_doc_type(page)
        cleaned       = clean_page(page)
        title         = reconstruct_title(page, cleaned)

        metadata = {
            "source":      page.source,
            "url":         page.url,
            "file_path":   page.file_path,
            "title":       title,
            "doc_type":    page.doc_type,
            "page_number": page.page_number,
        }

        chunks = chunk_page(page.doc_type, cleaned, metadata)
        print(f"    [{page.source}] {title[:50]!r} ({page.doc_type}) → {len(chunks)} chunks")
        all_docs.extend(chunks)
    return all_docs


def run_pipeline(embed: bool = True) -> list[Document]:
    print("\n" + "="*60)
    print("WafaInvest Intelligence — Pipeline d'ingestion")
    print("="*60)

    all_documents: list[Document] = []

    # ── 1. JSON scrappé Attijariwafa ──
    print("\n[1/5] Chargement JSON Attijariwafa...")
    pages = load_json_scrapped(
        "data/raw/attijari/json_web_scrapped/attijari_data_rag.json",
        "attijari"
    )
    print(f"  → {len(pages)} pages chargées")
    all_documents.extend(process_pages(pages))

    # ── 2. PDFs Attijariwafa ──
    print("\n[2/5] Chargement PDFs Attijariwafa...")
    pages = load_pdfs_from_docs("data/raw/attijari/docs", "attijari")
    print(f"  → {len(pages)} PDFs chargés")
    all_documents.extend(process_pages(pages))

    # ── 3. JSON scrappé AMMC ──
    print("\n[3/5] Chargement JSON AMMC...")
    pages = load_json_scrapped(
        "data/raw/ammc/json_web_scrapped/ammc_data_rag.json",
        "ammc"
    )
    print(f"  → {len(pages)} pages chargées")
    all_documents.extend(process_pages(pages))

    # ── 4. PDFs AMMC ──
    print("\n[4/5] Chargement PDFs AMMC...")
    pages = load_pdfs_from_docs("data/raw/ammc/docs", "ammc")
    print(f"  → {len(pages)} PDFs chargés")
    all_documents.extend(process_pages(pages))

    # ── 5. PDFs Bank Al-Maghrib ──
    print("\n[5/5] Chargement PDFs Bank Al-Maghrib...")
    pages = load_pdfs_from_docs("data/raw/bank_al_maghrib/docs", "bank_al_maghrib")
    print(f"  → {len(pages)} PDFs chargés")
    all_documents.extend(process_pages(pages))

    # ── Résumé chunking ──
    print("\n" + "="*60)
    print(f"CHUNKING TERMINÉ — {len(all_documents)} chunks")
    sources_count = {}
    for doc in all_documents:
        src = doc.metadata.get("source", "inconnu")
        sources_count[src] = sources_count.get(src, 0) + 1
    for src, count in sources_count.items():
        print(f"  {src:20s} → {count} chunks")
    print("="*60)

    # ── Embedding + insertion ChromaDB ──
    if embed and all_documents:
        print("\nChargement du modèle d'embedding...")
        embedding_model = load_embedding_model()

        vectorstore = insert_documents(
            documents=all_documents,
            embedding_model=embedding_model,
            batch_size=64,
        )

        stats = collection_stats(vectorstore)
        print(f"\n{'='*60}")
        print(f"CHROMADB — {stats['total_chunks']} chunks indexés")
        print(f"  Par source   : {stats['by_source']}")
        print(f"  Par doc_type : {stats['by_doc_type']}")
        print(f"{'='*60}")

    return all_documents