# src/rag/chat.py

from .chain import WafaInvestRAGChain


def run_chat(chain: WafaInvestRAGChain) -> None:
    """
    Interface conversationnelle en ligne de commande.
    Commandes spéciales :
        /quit   → quitter
        /reset  → nouvelle session
        /src    → afficher les sources du dernier échange
        /help   → afficher les commandes
    """
    print("\n" + "="*60)
    print("  WafaInvest Intelligence — Assistant RAG")
    print("  Tapez /help pour les commandes disponibles")
    print("="*60 + "\n")

    last_sources = []

    while True:
        try:
            user_input = input("Conseiller › ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminée.")
            break

        if not user_input:
            continue

        # ── Commandes spéciales ──
        if user_input == "/quit":
            print("Au revoir.")
            break

        elif user_input == "/reset":
            chain.reset()
            last_sources = []
            continue

        elif user_input == "/src":
            if not last_sources:
                print("Aucune source disponible.")
            else:
                print(f"\n{len(last_sources)} source(s) utilisée(s) :")
                for i, doc in enumerate(last_sources, 1):
                    title  = doc.metadata.get("title", "?")
                    source = doc.metadata.get("source", "?")
                    score  = doc.metadata.get("rerank_score", "?")
                    url    = doc.metadata.get("url", "")
                    print(f"  [{i}] {title} ({source}) — score: {score}")
                    if url:
                        print(f"       {url}")
            continue

        elif user_input == "/help":
            print("\nCommandes disponibles :")
            print("  /quit   → quitter la session")
            print("  /reset  → démarrer une nouvelle conversation")
            print("  /src    → voir les sources du dernier échange")
            print("  /help   → afficher ce message\n")
            continue

        # ── Question normale ──
        print("\nWafaInvest › ", end="", flush=True)

        result = chain.ask(question=user_input, verbose=False)

        print(result["answer"])
        print(f"\n  [Tour {result['turn']} — {len(result['sources'])} source(s) — tapez /src pour détails]\n")

        last_sources = result["sources"]