# app/ui.py

import sys
import os

# ── Ensure project root is in Python path regardless of where streamlit is launched from ──
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

from src.embeddings.embedder import load_embedding_model
from src.embeddings.store    import get_vectorstore
from src.embeddings.reranker import load_reranker
from src.rag.retriever       import WafaInvestRetriever
from src.rag.chain           import WafaInvestRAGChain
from src.rag.memory          import ConversationMemory

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="WafaInvest Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(90deg, #C8102E 0%, #8B0000 100%);
        padding: 1.2rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.2rem 0 0 0;
        font-size: 0.9rem;
    }

    /* Chat messages */
    .chat-user {
        background: #f0f2f6;
        border-radius: 12px 12px 2px 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        margin-left: 15%;
        border-left: 3px solid #C8102E;
    }
    .chat-assistant {
        background: #ffffff;
        border-radius: 12px 12px 12px 2px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        margin-right: 15%;
        border: 1px solid #e0e0e0;
        border-left: 3px solid #1f618d;
    }

    /* Source cards */
    .source-card {
        background: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.85rem;
    }
    .source-card .score-badge {
        background: #C8102E;
        color: white;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .source-card .type-badge {
        background: #1f618d;
        color: white;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 0.75rem;
        margin-left: 4px;
    }

    /* Sidebar */
    .filter-section {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    /* Turn counter */
    .turn-badge {
        color: #888;
        font-size: 0.75rem;
        text-align: right;
        margin-top: 0.3rem;
    }

    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Load RAG components (cached — loaded once)
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner="Chargement du modèle d'embedding...")
def load_embedding():
    return load_embedding_model()

@st.cache_resource(show_spinner="Connexion à ChromaDB...")
def load_store(_embedding_model):
    return get_vectorstore(_embedding_model)

@st.cache_resource(show_spinner="Chargement du reranker...")
def load_rerank():
    return load_reranker()

@st.cache_resource(show_spinner="Initialisation de la chaîne RAG...")
def load_chain(_vectorstore, _reranker):
    retriever = WafaInvestRetriever(
        vectorstore=_vectorstore,
        reranker=_reranker,
        k_retrieve=20,
        k_final=5,
    )
    return WafaInvestRAGChain(
        retriever=retriever,
        backend="mistral_api",
        temperature=0.1,
    )


# ──────────────────────────────────────────────
# Session state initialization
# ──────────────────────────────────────────────

def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory(max_turns=10)
    if "chain_ready" not in st.session_state:
        st.session_state.chain_ready = False


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.image("attijari.png", width=180)
        st.markdown("---")

        # ── Filters ──
        st.markdown("### 🔍 Filtres de recherche")

        st.markdown('<div class="filter-section">', unsafe_allow_html=True)

        filter_source = st.selectbox(
            "Source documentaire",
            options=["Toutes les sources", "attijari", "ammc", "bank_al_maghrib"],
            index=0,
            help="Restreindre la recherche à une source spécifique"
        )

        filter_doc_type = st.selectbox(
            "Type de document",
            options=[
                "Tous les types",
                "legal_contract",
                "product_sheet",
                "educational",
                "regulatory",
                "market_data",
                "general",
            ],
            index=0,
            help="Restreindre la recherche à un type de document"
        )

        st.markdown('</div>', unsafe_allow_html=True)

        # ── RAG settings ──
        st.markdown("### ⚙️ Paramètres RAG")
        st.markdown('<div class="filter-section">', unsafe_allow_html=True)

        k_final = st.slider(
            "Nombre de sources retournées",
            min_value=1, max_value=10, value=5,
            help="Nombre de chunks passés au LLM après reranking"
        )

        backend = st.radio(
            "Backend LLM",
            options=["mistral_api", "ollama"],
            index=0,
            horizontal=True,
        )

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Session control ──
        st.markdown("### 💬 Session")
        turn_count = len(st.session_state.messages) // 2
        st.caption(f"Tours de conversation : **{turn_count}** / 10")

        if st.button("🔄 Nouvelle session", use_container_width=True):
            st.session_state.messages   = []
            st.session_state.last_sources = []
            st.session_state.memory     = ConversationMemory(max_turns=10)
            if "rag_chain" in st.session_state:
                st.session_state.rag_chain.reset()
            st.rerun()

        st.markdown("---")
        st.caption("WafaInvest Intelligence v1.0")
        st.caption("Attijariwafa Bank × AMMC × Bank Al-Maghrib")

    # Resolve filter values
    resolved_source   = None if filter_source   == "Toutes les sources" else filter_source
    resolved_doc_type = None if filter_doc_type == "Tous les types"     else filter_doc_type

    return resolved_source, resolved_doc_type, k_final, backend


# ──────────────────────────────────────────────
# Source viewer panel
# ──────────────────────────────────────────────

def render_sources_panel(sources: list):
    if not sources:
        st.info("Les sources apparaîtront ici après votre première question.")
        return

    st.markdown(f"**{len(sources)} source(s) utilisée(s)**")

    for i, doc in enumerate(sources, 1):
        title    = doc.metadata.get("title", "Document")[:60]
        source   = doc.metadata.get("source", "")
        doc_type = doc.metadata.get("doc_type", "")
        score    = doc.metadata.get("rerank_score", "")
        url      = doc.metadata.get("url", "")
        content  = doc.page_content

        with st.expander(f"[{i}] {title}", expanded=(i == 1)):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    f'<span class="score-badge">score {score}</span>'
                    f'<span class="type-badge">{doc_type}</span>'
                    f'<span style="margin-left:8px;color:#555;font-size:0.8rem">'
                    f'{source}</span>',
                    unsafe_allow_html=True,
                )
            if url:
                st.caption(f"🔗 {url}")

            st.markdown("---")
            st.markdown(
                f'<div style="font-size:0.85rem;color:#333;'
                f'max-height:200px;overflow-y:auto;'
                f'white-space:pre-wrap;">{content}</div>',
                unsafe_allow_html=True,
            )


# ──────────────────────────────────────────────
# Chat panel
# ──────────────────────────────────────────────

def render_chat(chain: WafaInvestRAGChain, filter_source, filter_doc_type, k_final):

    # ── Display history ──
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🏦"):
                st.markdown(msg["content"])

    # ── Input ──
    question = st.chat_input(
        "Posez votre question sur les produits ou politiques WafaInvest..."
    )

    if question:
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)

        # Update k_final on retriever
        chain.retriever.k_final = k_final

        # Generate answer with spinner
        with st.chat_message("assistant", avatar="🏦"):
            with st.spinner("Recherche en cours..."):
                result = chain.ask(
                    question=question,
                    filter_source=filter_source,
                    filter_doc_type=filter_doc_type,
                )

            st.markdown(result["answer"])
            st.caption(
                f"Tour {result['turn']} · "
                f"{len(result['sources'])} source(s) · "
                f"Filtres: source={filter_source or 'toutes'} "
                f"| type={filter_doc_type or 'tous'}"
            )

        # Save to session
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
        })
        st.session_state.last_sources = result["sources"]

        st.rerun()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    init_session()

    # ── Header ──
    st.markdown("""
    <div class="main-header">
        <h1>🏦 WafaInvest Intelligence</h1>
        <p>Assistant RAG pour conseillers financiers · Attijariwafa Bank</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ──
    filter_source, filter_doc_type, k_final, backend = render_sidebar()

    # ── Load RAG components ──
    try:
        embedding_model = load_embedding()
        vectorstore     = load_store(embedding_model)
        reranker        = load_rerank()

        # Rebuild chain if backend changed
        chain_key = f"rag_chain_{backend}"
        if chain_key not in st.session_state:
            with st.spinner(f"Initialisation du backend {backend}..."):
                retriever = WafaInvestRetriever(
                    vectorstore=vectorstore,
                    reranker=reranker,
                    k_retrieve=20,
                    k_final=k_final,
                )
                chain = WafaInvestRAGChain(
                    retriever=retriever,
                    memory=st.session_state.memory,
                    backend=backend,
                    temperature=0.1,
                )
                st.session_state[chain_key] = chain

        chain = st.session_state[chain_key]
        chain.memory = st.session_state.memory

    except Exception as e:
        st.error(f"Erreur lors du chargement des composants RAG : {e}")
        st.stop()

    # ── Two-column layout ──
    col_chat, col_sources = st.columns([3, 2])

    with col_chat:
        st.markdown("### 💬 Conversation")
        render_chat(chain, filter_source, filter_doc_type, k_final)

    with col_sources:
        st.markdown("### 📄 Sources utilisées")
        render_sources_panel(st.session_state.last_sources)


if __name__ == "__main__":
    main()