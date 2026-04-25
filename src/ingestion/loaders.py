# src/ingestion/loaders.py

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import pdfplumber
from pdf2image import convert_from_path
import pytesseract


@dataclass
class RawPage:
    page_number: int
    title: str
    url: str
    content: str
    source: str        # "attijari" | "ammc" | "bank_al_maghrib"
    doc_type: str = ""
    file_path: str = ""


# ──────────────────────────────────────────────
# Chargement des JSONs web scrappés
# ──────────────────────────────────────────────

def load_json_scrapped(json_path: str, source_name: str) -> list[RawPage]:
    path = Path(json_path)
    if not path.exists():
        print(f"  [WARN] Fichier introuvable : {json_path}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Accepter soit une liste soit un dict racine
    if isinstance(data, dict):
        data = [data]

    pages = []
    for i, page in enumerate(data):

        # ── Lecture robuste : tente "title" puis "titre" ──
        title = (
            page.get("title")
            or page.get("titre")
            or ""
        )

        # ── Lecture robuste : tente "content" puis "contenu" puis "texte" ──
        content = (
            page.get("content")
            or page.get("contenu")
            or page.get("texte")
            or page.get("text")
            or page.get("body")
            or ""
        )

        # ── Lecture robuste : tente "url" puis "lien" ──
        url = (
            page.get("url")
            or page.get("lien")
            or ""
        )

        if not content:
            print(f"  [WARN] Page {i+1} ({source_name}) : contenu vide. Clés disponibles : {list(page.keys())}")

        pages.append(RawPage(
            page_number=i + 1,
            title=title,
            url=url,
            content=content,
            source=source_name,
            file_path=json_path
        ))

    return pages


# ──────────────────────────────────────────────
# Vérification qualité d'un PDF
# ──────────────────────────────────────────────

def _is_pdf_native(pdf_path: str) -> bool:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if not pdf.pages:
                return False
            sample = pdf.pages[0].extract_text() or ""
            return len(sample.strip()) > 80
    except Exception:
        return False


# ──────────────────────────────────────────────
# Extraction texte natif avec pdfplumber
# ──────────────────────────────────────────────

def _extract_native_pdf(pdf_path: str) -> str:
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            full_text += text + "\n"
    return full_text


# ──────────────────────────────────────────────
# Extraction OCR pour PDFs scannés
# ──────────────────────────────────────────────

def _extract_ocr_pdf(pdf_path: str, lang: str = "fra+ara") -> str:
    images = convert_from_path(pdf_path, dpi=300)
    full_text = ""
    for img in images:
        text = pytesseract.image_to_string(img, lang=lang)
        full_text += text + "\n"
    return full_text


# ──────────────────────────────────────────────
# Chargement de tous les PDFs d'un dossier docs/
# ──────────────────────────────────────────────

def load_pdfs_from_docs(docs_folder: str, source_name: str) -> list[RawPage]:
    folder = Path(docs_folder)
    if not folder.exists():
        print(f"  [WARN] Dossier introuvable : {docs_folder}")
        return []

    pdf_files = list(folder.glob("**/*.pdf"))
    if not pdf_files:
        print(f"  [INFO] Aucun PDF trouvé dans : {docs_folder}")
        return []

    pages = []
    for i, pdf_path in enumerate(pdf_files):
        print(f"    Chargement PDF ({source_name}) : {pdf_path.name}")
        try:
            if _is_pdf_native(str(pdf_path)):
                content = _extract_native_pdf(str(pdf_path))
                extraction_method = "native"
            else:
                print(f"      → PDF scanné détecté, OCR en cours...")
                content = _extract_ocr_pdf(str(pdf_path))
                extraction_method = "ocr"

            pages.append(RawPage(
                page_number=i + 1,
                title=pdf_path.stem.replace("_", " ").replace("-", " ").capitalize(),
                url="",
                content=content,
                source=source_name,
                file_path=str(pdf_path)
            ))
            print(f"      → {len(content)} caractères extraits ({extraction_method})")

        except Exception as e:
            print(f"      [ERROR] Impossible de lire {pdf_path.name} : {e}")

    return pages