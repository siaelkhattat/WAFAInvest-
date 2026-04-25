# src/rag/retriever.py

from langchain_core.documents import Document
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

from ..embeddings.store    import get_vectorstore, similarity_search
from ..embeddings.reranker import load_reranker, rerank


class WafaInvestRetriever:
    """
    Retriever hybride en deux étapes :
      1. Recherche vectorielle dense → top-20 candidats
      2. Reranking cross-encoder    → top-5 pertinents

    Supporte les filtres par source et doc_type pour
    permettre des recherches ciblées (ex: uniquement
    les fiches produits Attijariwafa).
    """

    def __init__(
        self,
        vectorstore: Chroma     = None,
        reranker: CrossEncoder  = None,
        k_retrieve: int         = 20,
        k_final: int            = 5,
    ):
        self.vectorstore = vectorstore or get_vectorstore()
        self.reranker    = reranker    or load_reranker()
        self.k_retrieve  = k_retrieve
        self.k_final     = k_final

    def retrieve(
        self,
        query: str,
        filter_source: str   = None,
        filter_doc_type: str = None,
    ) -> list[Document]:
        """
        Pipeline complet de retrieval pour une requête.
        Retourne les k_final documents les plus pertinents
        avec leur score de reranking dans les métadonnées.
        """
        # ── Étape 1 : recherche vectorielle ──
        candidates = similarity_search(
            query=query,
            vectorstore=self.vectorstore,
            k=self.k_retrieve,
            filter_source=filter_source,
            filter_doc_type=filter_doc_type,
        )

        if not candidates:
            return []

        # ── Étape 2 : reranking ──
        top_docs = rerank(
            query=query,
            documents=candidates,
            reranker=self.reranker,
            top_k=self.k_final,
        )

        return top_docs

    def format_context(self, documents: list[Document]) -> str:
        """
        Formate les documents récupérés en bloc de contexte
        lisible pour le LLM. Chaque chunk est séparé et annoté
        avec sa source pour permettre la citation.
        """
        if not documents:
            return "Aucun document pertinent trouvé."

        parts = []
        for i, doc in enumerate(documents, 1):
            title    = doc.metadata.get("title", "Document")
            source   = doc.metadata.get("source", "")
            doc_type = doc.metadata.get("doc_type", "")
            score    = doc.metadata.get("rerank_score", "")
            url      = doc.metadata.get("url", "")

            header = f"[SOURCE {i}] {title} ({source} — {doc_type})"
            if url:
                header += f"\n{url}"
            if score:
                header += f" | score: {score}"

            parts.append(f"{header}\n{doc.page_content}")

        return "\n\n---\n\n".join(parts)