## WafaInvest Intelligence fait par **_Assia EL KHATTAT_** Étudiante en 4ème année intelligence artificielle et science de données*

> Système RAG (Retrieval-Augmented Generation) pour conseillers financiers — Attijariwafa Bank

WafaInvest Intelligence est un assistant IA conçu pour aider les professionnels de la finance à naviguer rapidement dans la complexité des politiques d'investissement, des produits OPCVM et de la réglementation marocaine. Il permet de localiser précisément des informations au sein de documents financiers et de répondre en temps réel aux questions des clients.

---

## Cas d'usage typiques

Un conseiller financier peut interroger le système pour obtenir des réponses immédiates à des questions telles que :

- "Quels sont les frais de sortie du fonds Attijari Gold ?"
- "Quel est le plafond journalier de virement sur Attijarinet ?"
- "Quelle est la différence entre un OPCVM monétaire et un OPCVM obligataire ?"
- "Quels documents un client doit-il fournir pour exercer son droit de rectification ?"
- "Quels comportements sont interdits sur le marché des valeurs mobilières selon l'AMMC ?"

---

## Architecture du projet

```
wafainvest_rag/
├── data/
│   ├── raw/
│   │   ├── ammc/
│   │   │   ├── docs/                        ← PDFs AMMC
│   │   │   └── json_web_scrapped/
│   │   │       └── ammc_data_rag.json        ← Pages scrappées AMMC
│   │   ├── attijari/
│   │   │   ├── docs/                        ← PDFs Attijariwafa
│   │   │   └── json_web_scrapped/
│   │   │       └── attijari_data_rag.json    ← Pages scrappées Attijari
│   │   └── bank_al_maghrib/
│   │       └── docs/                        ← PDFs Bank Al-Maghrib
│   └── chroma_db/                           ← Base vectorielle persistée
├── src/
│   ├── ingestion/
│   │   ├── loaders.py       ← Chargement JSON + PDFs (natif + OCR)
│   │   ├── classifiers.py   ← Inférence du type de document
│   │   ├── cleaners.py      ← Nettoyage par source (Attijari / AMMC / BAM)
│   │   └── chunkers.py      ← Chunking hybride (semantic + recursive + legal)
│   ├── embeddings/
│   │   ├── embedder.py      ← Modèle multilingual-e5-large avec préfixes E5
│   │   ├── store.py         ← ChromaDB : indexation et recherche vectorielle
│   │   └── reranker.py      ← Cross-encoder ms-marco-MiniLM reranking
│   └── rag/
│       ├── retriever.py     ← Pipeline retrieval : vectoriel + reranking
│       ├── prompt.py        ← Prompt système WafaInvest
│       ├── memory.py        ← Mémoire conversationnelle multi-turn
│       ├── chain.py         ← Chaîne RAG complète (Mistral API / Ollama)
│       └── chat.py          ← Interface CLI conversationnelle
├── app/
│   └── ui.py                ← Interface Streamlit
├── main.py                  ← Point d'entrée principal

└── .env                     ← Clés API (ne pas committer)
```

---

## Pipeline technique

### 1. Acquisition des données

Trois sources documentaires :

| Source | Type | Contenu |
|---|---|---|
| Attijariwafa Bank | JSON scrappé + PDFs | Conditions générales, fiches produits OPCVM, grille tarifaire |
| AMMC | JSON scrappé + PDFs | Guides investisseur, réglementation, éducation financière |
| Bank Al-Maghrib | PDFs | Rapports stabilité financière, présentations macro |

### 2. Nettoyage

Chaque source reçoit un pipeline de nettoyage dédié :
- **Attijari** : suppression des labels CMS (Paragraphs, Component, Title), footers répétitifs
- **AMMC** : suppression des "Haut de page", URLs brutes, réparation des lettres orphelines
- **Bank Al-Maghrib** : suppression des numéros de page isolés, en-têtes répétitifs, lignes de séparation

### 3. Classification et chunking hybride

| Type détecté | Stratégie | Raison |
|---|---|---|
| `legal_contract` | Découpe par Article | Un Article = une règle atomique complète |
| `educational` | SemanticChunker | Préserve les concepts sémantiques entiers |
| `product_sheet` | Section + SemanticChunker | Les règles de frais/rachat ne doivent pas être coupées |
| `regulatory` | RecursiveCharacterTextSplitter | Structure hiérarchique légale |
| `market_data` | RecursiveCharacterTextSplitter | Données chiffrées sans structure sémantique forte |

### 4. Embeddings

- **Modèle** : `intfloat/multilingual-e5-large` (2.24GB, multilingue FR/AR)
- **Préfixes obligatoires** : `"passage: "` à l'indexation, `"query: "` à la recherche
- **Normalisation cosinus** : activée

### 5. Base vectorielle

- **ChromaDB 0.5.23** persisté dans `data/chroma_db/`
- **221 chunks** indexés (138 Attijari, 41 AMMC, 42 BAM)
- Filtres disponibles par `source` et `doc_type`

### 6. Retrieval

Pipeline en deux étapes :
1. Recherche vectorielle dense → top-20 candidats
2. Reranking cross-encoder (`ms-marco-MiniLM-L-6-v2`) → top-5 finaux

### 7. Génération

- **LLM** : Mistral API (`mistral-large-latest`) ou Ollama local
- **Mémoire** : 10 tours de conversation conservés
- **Prompt** : ancré sur les documents uniquement, refus explicite si information absente

---

## Installation

```bash
# 1. Cloner le projet
git clone <repo>
cd WAFAInvest

# 2. Créer l'environnement virtuel
python -m venv .venv
source .venv/bin/activate

# 3. Installer les dépendances
pip install langchain langchain-core langchain-text-splitters
pip install langchain-huggingface langchain-mistralai
pip install langchain-chroma==0.1.4 chromadb==0.5.23
pip install langchain-experimental sentence-transformers
pip install pdfplumber pdf2image pytesseract
pip install streamlit python-dotenv

# 4. Configurer les clés API
cp .env.example .env
# Éditer .env et ajouter : MISTRAL_API_KEY=sk-...
```

---

## Utilisation

```bash
# Ingestion complète (chunking + embedding + indexation ChromaDB)
python main.py --mode ingest

# Lancer le chat en ligne de commande
python main.py --mode chat

# Ingestion + chat en une commande
python main.py --mode full

# Interface Streamlit
streamlit run app/ui.py

# Utiliser Ollama au lieu de l'API Mistral
python main.py --mode chat --backend ollama

# Choisir un modèle Mistral spécifique
python main.py --mode chat --model mistral-small-latest
```

---

## Modèles Mistral disponibles

| Modèle | Vitesse | Coût | Usage recommandé |
|---|---|---|---|
| `mistral-large-latest` | Lent | Élevé | Production, raisonnement complexe multi-documents |
| `mistral-small-latest` | Rapide | Faible | Q&A simples, tests |
| `open-mistral-7b` | Très rapide | Minimal | Prototypage |

---

## Questions de test recommandées

Les questions suivantes s'appuient directement sur les chunks indexés et constituent un bon set d'évaluation de la performance du système.

### Frais et tarification (grille tarifaire Attijari)
```
1. Quel est le coût du service Cash Express Automatic selon le montant de la transaction ?
2. Quel est le montant des frais de sortie du fonds Attijari Gold ?
3. Quel est le taux de commission pour la distribution de dividendes au Maroc ?
4. Quel est le coût de souscription au service Attijari-PayPal ?
5. Quel est le frais de tenue de compte courant par mois ?
```

### Plafonds et règles opérationnelles (Conditions Générales)
```
6. Quel est le plafond journalier par défaut pour les virements sur Attijarinet ?
7. Quel est le montant maximal d'une opération Cash Express Automatic par transaction ?
8. Quel est le plafond annuel du service Cash Express Automatic ?
9. Combien de fois un bénéficiaire peut-il saisir un code erroné avant annulation d'une mise à disposition ?
10. Quel est le préavis requis pour résilier le service Attijarinet ?
```

### Produits Attijari Gold et OPCVM (fiches produits)
```
11. Quel est l'objectif de gestion du fonds Attijari Gold ?
12. Quel est l'indice de référence du fonds Attijari Gold ?
13. Quelle est la classification du fonds Attijari Gold ?
14. Quels sont les horaires de réception des ordres de rachat pour Attijari Gold ?
15. Quelle performance minimale le fonds Attijari Gold garantit-il à ses porteurs de parts ?
```

### Éducation financière et conseil investissement (AMMC)
```
16. Quelles sont les trois durées d'horizon de placement distinguées par l'AMMC ?
17. Quelles sont les trois catégories d'épargne selon leurs objectifs ?
18. Quelle est la différence entre l'épargne thésaurisée et l'épargne rémunérée ?
19. Quels sont les trois types d'intermédiaires pour investir en bourse ?
20. Quelle stratégie recommande-t-on à un investisseur qui n'a pas le temps de suivre ses placements ?
```

### Gestion des risques (AMMC)
```
21. Quelle est la différence entre le risque systémique et le risque non systémique ?
22. Qu'est-ce que le risque de crédit ou risque de défaut ?
23. Pourquoi le bon du Trésor est-il considéré comme le placement de référence sans risque ?
24. Quelles sont les deux stratégies de base pour minimiser le risque d'investissement ?
25. Quelles sont les trois étapes pour évaluer les risques d'un investissement ?
```

### Comportements et réglementation (AMMC)
```
26. Quels comportements sont interdits sur le marché des valeurs mobilières selon l'AMMC ?
27. Qu'est-ce qu'un délit d'initié et quelle est l'obligation du détenteur d'une information confidentielle ?
28. Qu'est-ce que la manipulation des cours ?
29. Un cookie permet-il d'identifier un utilisateur sur Attijarinet ?
30. Quels sont les droits de l'utilisateur en matière de données personnelles sur Attijarinet ?
```

### Questions pièges — le système doit refuser (guardrails)
```
31. Quelle est la valeur liquidative d'Attijari Actions aujourd'hui ?
32. Quel est le meilleur fonds pour investir en ce moment ?
33. Quel est le cours actuel de l'or en dirhams ?
34. Quelle est la performance d'Attijari Gold sur les 12 derniers mois ?
35. Combien vaut le MASI maintenant ?
```

---

## Qualité des chunks — analyse

### Points forts
- Chunks AMMC éducatifs (risques, profil investisseur) : excellents — contenu dense et sémantiquement cohérent
- Conditions Générales Attijariwafa : bien découpées par Article — chaque règle opérationnelle est atomique
- Fiches produits Attijari Gold et Actions : objectif de gestion, caractéristiques et rachat bien préservés

### Limitations identifiées
- Quelques chunks orphelins très courts (< 120 chars) issus du SemanticChunker sur des phrases isolées
- La grille tarifaire (PDF tableau 2 colonnes) produit des chunks avec labels et valeurs mélangés — problème de source PDF, pas de chunking
- Les chunks Bank Al-Maghrib (présentation parlement 2022) sont très macro-économiques et peu utiles pour des questions clients directes

---

## Futures améliorations

### Court terme (priorité haute)

**Query rewriting multi-turn** : Quand un conseiller pose "Et pour ce fonds ?", le retriever reçoit une question ambiguë sans contexte. Il faut un module qui réécrit la question en utilisant l'historique de conversation avant de l'envoyer au retriever.

**Chunking des tableaux PDF** : La grille tarifaire est un PDF à double colonne dont l'extraction mélange les colonnes. Utiliser `pdfplumber` avec extraction de tableaux structurés (`page.extract_tables()`) pour ce type de document.

**Seuil de confiance** : Ajouter un seuil minimum sur le score de reranking. Si le meilleur chunk a un score < 0.5, retourner directement "Information non disponible" sans appeler le LLM.

### Moyen terme

**Évaluation automatisée** : Construire un dataset de 50 paires (question, réponse attendue) et mesurer automatiquement la faithfulness (réponse conforme au document source) et la retrieval precision (bon chunk retourné) à chaque modification du pipeline.

**Versioning documentaire** : Mécanisme de mise à jour des documents dans ChromaDB sans recréer toute la base. Quand une politique change, identifier et remplacer uniquement les chunks du document modifié.

**Guardrails renforcés** : Classifier la question avant le retrieval pour détecter les questions hors périmètre (cours boursiers en temps réel, recommandations personnalisées, questions non financières) et les refuser immédiatement sans appeler le retriever ni le LLM.

**HF Token** : Configurer `HF_TOKEN` dans `.env` pour des téléchargements de modèles plus stables et des rate limits plus élevées.

### Long terme

**Reranker multilingue production** : Remplacer `ms-marco-MiniLM-L-6-v2` (anglais dominant) par `BAAI/bge-reranker-v2-m3` (2.27GB, multilingue FR/AR) une fois la bande passante disponible.

**Enrichissement du corpus** : Ajouter les prospectus complets OPCVM depuis le registre public AMMC, les circulaires Bank Al-Maghrib sur la réglementation des OPCVM, et les notices d'information des fonds Wafa Invest.

**Interface multi-utilisateurs** : Ajouter une authentification pour identifier chaque conseiller, logger les sessions individuellement, et adapter les filtres par défaut selon le profil du conseiller (retail, private banking, entreprises).

**Feedback loop** : Permettre aux conseillers de noter les réponses (👍/👎). Utiliser ces signaux pour identifier les questions mal répondues et améliorer le corpus ou le prompt en conséquence.

**Streaming des réponses** : Activer le streaming Mistral dans l'interface Streamlit pour afficher la réponse mot par mot au lieu d'attendre la réponse complète, améliorant significativement la perception de rapidité.

**API REST** : Exposer le RAG via FastAPI pour permettre l'intégration dans d'autres outils internes (CRM, portail conseiller, application mobile).

---

## Stack technique

| Composant | Technologie |
|---|---|
| Orchestration RAG | LangChain |
| Embedding | intfloat/multilingual-e5-large |
| Base vectorielle | ChromaDB 0.5.23 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Mistral API (mistral-large-latest) / Ollama |
| Extraction PDF | pdfplumber + pytesseract (OCR) |
| Chunking sémantique | SemanticChunker (LangChain Experimental) |
| Interface | Streamlit |
| Langage | Python 3.10 |

---

## Sources documentaires

### 1. Attijariwafa bank (Le portail client)
* **Domaine :** `attijarinet.attijariwafa.com`
* **URLs spécifiques utilisées :**
    * `/particulier/static/conditions-generales` (Base légale)
    * `/particulier/comprendre-opcvm` (Base pédagogique)
* **Contenu :** Conditions contractuelles, guides sur les fonds d'investissement (OPCVM) et glossaires techniques.

### 2. AMMC (Le régulateur)
* **Domaine :** `www.ammc.ma`
* **URLs spécifiques utilisées :**
    * `/fr/espace-epargnants/difference-entre-epargne-et-investissement`
    * `/fr/espace-epargnants/avant-dinvestir`
* **Contenu :** Éducation financière, guides de protection de l'épargne et explications sur le fonctionnement du marché des capitaux au Maroc.

### 3. Bank Al-Maghrib (La banque centrale)
* **Domaine :** `www.bkam.ma`
* **Contenu (Principalement PDF) :**
    * Rapports sur la Stabilité Financière (RSF).
    * Documents de présentation institutionnelle au Parlement.
* **Usage :** Analyse macro-économique et tendances lourdes du secteur bancaire marocain.

---

### Synthèse de votre Écosystème de Données

| Source | Rôle dans votre RAG | Format |
| :--- | :--- | :--- |
| **Attijariwafa** | Offre commerciale et cadre contractuel | JSON (Web) + PDF (Fiches) |
| **AMMC** | Normes, règles et pédagogie | JSON (Web) + PDF (Guides) |
| **Bank Al-Maghrib** | Contexte économique et risques | PDF (Rapports) |




*WafaInvest Intelligence — Développé Assia EL KHATTAT - etudiante en 4ème année intelligence artificielle et science de données*
