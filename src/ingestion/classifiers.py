# src/ingestion/classifiers.py

import re
from .loaders import RawPage


def infer_doc_type(page: RawPage) -> str:
    """
    Classifie chaque page selon son type documentaire.
    Utilisé pour dispatcher vers le bon pipeline de chunking.
    """
    url = page.url.lower()
    title = page.title.lower()
    content_preview = page.content[:400].lower()
    file_name = page.file_path.lower()

    # ── Documents légaux et contractuels ──
    if any(kw in content_preview for kw in [
        "article 1", "article 2", "préambule",
        "conditions générales", "conditions d'utilisation"
    ]):
        return "legal_contract"

    # ── Textes réglementaires (circulaires, dahirs, décrets) ──
    if any(kw in url + file_name for kw in [
        "textes-reglementaires", "circulaire", "dahir",
        "decret", "instruction", "note-de-service"
    ]):
        return "regulatory"

    # ── Fiches produits et prospectus ──
    if any(kw in url + file_name + title for kw in [
        "opcvm", "fonds", "prospectus", "fiche",
        "notice", "monetaire", "obligataire", "action"
    ]):
        return "product_sheet"

    # ── Contenu éducatif et pédagogique ──
    if any(kw in url + title for kw in [
        "comprendre", "avant-dinvestir", "epargne",
        "espace-epargnants", "difference-entre",
        "investir", "difference"
    ]):
        return "educational"

    # ── Données de marché / statistiques ──
    if any(kw in url + file_name for kw in [
        "statistiques", "cours", "valeurs-liquidatives",
        "performance", "rapport-annuel", "rapport_annuel"
    ]):
        return "market_data"

    # ── Rapports annuels / semestriels (PDFs) ──
    if any(kw in file_name + title for kw in [
        "rapport", "annual", "semestriel", "bilan"
    ]):
        return "market_data"

    return "general"