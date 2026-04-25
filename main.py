# main.py
# main.py — top of file, before any imports from src/
from dotenv import load_dotenv
load_dotenv()
import os
import argparse
from src.pipeline            import run_pipeline
from src.embeddings.embedder import load_embedding_model
from src.embeddings.store    import get_vectorstore
from src.embeddings.reranker import load_reranker
from src.rag.retriever       import WafaInvestRetriever
from src.rag.chain           import WafaInvestRAGChain, build_llm
from src.rag.memory          import ConversationMemory
from src.rag.chat            import run_chat


def main():
    parser = argparse.ArgumentParser(description="WafaInvest Intelligence RAG")

    parser.add_argument(
        "--mode",
        choices=["ingest", "chat", "full"],
        default="chat",
    )
    parser.add_argument(
        "--backend",
        choices=["mistral_api", "ollama"],
        default="mistral_api",
        help="mistral_api → Mistral cloud (needs MISTRAL_API_KEY)\n"
             "ollama      → local Mistral via Ollama"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name. "
             "mistral_api: 'mistral-large-latest' | 'mistral-small-latest' | 'open-mistral-7b'\n"
             "ollama:      'mistral' | 'mistral:7b-instruct'"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show retrieved documents for each question",
    )

    args = parser.parse_args()

    # ── INGEST ──
    if args.mode in ("ingest", "full"):
        print("\nStarting ingestion...")
        run_pipeline(embed=True)
        print("\nIngestion complete.")

    # ── CHAT ──
    if args.mode in ("chat", "full"):
        print("\nLoading RAG components...")

        embedding_model = load_embedding_model()
        vectorstore     = get_vectorstore(embedding_model)
        reranker        = load_reranker()

        retriever = WafaInvestRetriever(
            vectorstore=vectorstore,
            reranker=reranker,
            k_retrieve=20,
            k_final=5,
        )

        chain = WafaInvestRAGChain(
            retriever=retriever,
            backend=args.backend,
            model=args.model,
            temperature=0.1,
            # api_key can also be passed here explicitly instead of env var
            # api_key="sk-..."
        )

        print(f"Backend : {args.backend}")
        print(f"Model   : {args.model or 'default for backend'}\n")

        run_chat(chain)


if __name__ == "__main__":
    main()