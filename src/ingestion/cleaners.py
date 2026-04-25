# src/ingestion/cleaners.py

import re
from pathlib import Path
from .loaders import RawPage

# ──────────────────────────────────────────────
# Patterns footer — ligne par ligne, sans DOTALL
# ──────────────────────────────────────────────

FOOTER_LINE_PATTERNS = [
    r'^Nos sites$',
    r'^Attijariwafa bank Groupe$',
    r'^Attijarinet Entreprise$',
    r'^Attijari-connect$',
    r'^DocNet$',
    r'^Attijari-PayPal$',
    r'^Waf@bailOnLine$',
    r'^Infos utiles$',
    r'^Contactez-nous$',
    r'^Sécurité et confidentialité$',
    r'^Mentions légales$',
    r'^Copyright\s*©\s*\d{4}.*$',
    r'^Attijari\s*net$',
    # NOTE : "Tarifs", "FAQ", "Tout", "Entreprise" retirés car trop génériques
    # — ils peuvent apparaître légitimement dans le contenu documentaire
]

# ──────────────────────────────────────────────
# Artefacts UI / CMS Attijariwafa
# Uniquement les labels qui n'apparaissent JAMAIS dans du contenu réel
# ──────────────────────────────────────────────

ATTIJARI_UI_LABELS = [
    r'^Paragraphs$',
    r'^Component$',
    r'^Title$',
    r'^Particulier\s*-\s*Professionnel$',
    r'^Impayés$',
    r'^Factures$',
    r'^Cartes$',
]

# ──────────────────────────────────────────────
# Patterns bruit AMMC
# ──────────────────────────────────────────────

AMMC_NOISE_LINE_PATTERNS = [
    r'^Haut de page$',
    r"^L'essentiel sur .{0,80} en quelques minutes\.$",
    r"^Plus d'animations$",
    r'^https?://\S+$',
    r'^Ou résumé marché .{0,60}$',
    r'^Service Enquêtes & Surveillance$',
]


# ──────────────────────────────────────────────
# Nettoyage ligne par ligne — sans DOTALL, sans IGNORECASE global
# IGNORECASE uniquement sur les patterns footer qui ne risquent pas
# de matcher du contenu légitime
# ──────────────────────────────────────────────

def _remove_noise_lines(text: str, patterns: list[str], ignore_case: bool = False) -> str:
    """
    Supprime les lignes qui matchent exactement un pattern.
    ignore_case=False par défaut pour éviter d'effacer du contenu légitime.
    """
    flags = re.IGNORECASE if ignore_case else 0
    lines = text.split('\n')
    cleaned = [
        line for line in lines
        if not any(re.match(p, line.strip(), flags) for p in patterns)
    ]
    return '\n'.join(cleaned)


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'[ \t]+\n', '\n', text)
    return text.strip()


# ──────────────────────────────────────────────
# Nettoyeurs par source
# ──────────────────────────────────────────────

def clean_common(text: str) -> str:
    text = _remove_noise_lines(text, FOOTER_LINE_PATTERNS, ignore_case=False)
    text = _normalize_whitespace(text)
    return text


def clean_attijari(text: str) -> str:
    all_patterns = FOOTER_LINE_PATTERNS + ATTIJARI_UI_LABELS
    text = _remove_noise_lines(text, all_patterns, ignore_case=False)
    text = _normalize_whitespace(text)
    return text


def clean_ammc(text: str) -> str:
    all_patterns = FOOTER_LINE_PATTERNS + AMMC_NOISE_LINE_PATTERNS
    text = _remove_noise_lines(text, all_patterns, ignore_case=False)
    # Réparer les lettres orphelines : "L\nes questions" → "Les questions"
    text = re.sub(r'\b([A-ZÀ-Ü])\n([a-zà-ü])', r'\1\2', text)
    text = _normalize_whitespace(text)
    return text


def clean_bank_al_maghrib(text: str) -> str:
    text = _remove_noise_lines(text, FOOTER_LINE_PATTERNS, ignore_case=False)
    text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[-_=]{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^Bank Al-Maghrib\s*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'^BANK AL-MAGHRIB\s*$', '', text, flags=re.MULTILINE)
    text = _normalize_whitespace(text)
    return text


# ──────────────────────────────────────────────
# Reconstruction du titre manquant
# ──────────────────────────────────────────────

def reconstruct_title(page: RawPage, cleaned_content: str) -> str:
    if page.title and page.title.lower() not in ["sans titre", "", "none"]:
        return page.title

    if page.url:
        url_slug = page.url.rstrip('/').split('/')[-1]
        url_slug = re.sub(r'%[0-9a-fA-F]{2}', '', url_slug)
        url_slug = url_slug.replace('-', ' ').replace('_', ' ').strip()
        if url_slug:
            return url_slug.capitalize()

    if page.file_path:
        stem = Path(page.file_path).stem
        return stem.replace("_", " ").replace("-", " ").capitalize()

    for line in cleaned_content.split('\n'):
        if len(line.strip()) > 10:
            return line.strip()[:80]

    return f"Document {page.page_number} - {page.source}"


# ──────────────────────────────────────────────
# Dispatcher principal
# ──────────────────────────────────────────────

def clean_page(page: RawPage) -> str:
    dispatch = {
        "attijari":        clean_attijari,
        "ammc":            clean_ammc,
        "bank_al_maghrib": clean_bank_al_maghrib,
    }
    cleaner = dispatch.get(page.source, clean_common)
    return cleaner(page.content)