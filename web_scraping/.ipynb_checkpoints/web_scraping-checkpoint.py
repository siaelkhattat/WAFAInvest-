import requests
from bs4 import BeautifulSoup
import json
import time


def scrape_ammc_pages(urls):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    results = []

    for url in urls:
        try:
            print(f"Scraping: {url}")
            response = requests.get(url, headers=headers, timeout=10, verify=False)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Extraction du titre principal
            title = soup.find('h1', class_='page-header')
            title_text = title.get_text(strip=True) if title else "Sans titre"

            # Ciblage de la zone de contenu (Structure spécifique AMMC)
            # Le contenu se trouve souvent dans la div 'content' ou 'field-items'
            content_div = soup.find('div', class_='field-items')

            if not content_div:
                # Fallback si la structure diffère
                content_div = soup.find('article') or soup.find('div', class_='region-content')

            # Nettoyage et extraction du texte
            if content_div:
                # On retire les éléments inutiles (scripts, styles, breadcrumbs)
                for unwanted in content_div(['script', 'style', 'nav']):
                    unwanted.decompose()

                # Extraction textuelle structurée
                text_content = content_div.get_text(separator='\n', strip=True)
            else:
                text_content = "Contenu non trouvé"

            results.append({
                "url": url,
                "title": title_text,
                "content": text_content,
                "metadata": {
                    "source": "AMMC Morocco",
                    "category": "Investissement/Épargne"
                }
            })

            # Pause respectueuse pour le serveur
            time.sleep(1)

        except Exception as e:
            print(f"Erreur sur {url}: {e}")

    return results


# Liste de vos URLs
urls_to_scrape = [
    "https://www.ammc.ma/fr/espace-epargnants/difference-entre-epargne-et-investissement",
    "https://www.ammc.ma/fr/espace-epargnants/avant-dinvestir-0",
    "https://www.ammc.ma/fr/espace-epargnants/comment-investir-en-professionnel"
]

# Exécution
data = scrape_ammc_pages(urls_to_scrape)

# Sauvegarde pour le système RAG
with open('../data/raw/ammc/json_web-scrapped/ammc_data_rag.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=4)

print(f"\nExtraction terminée. {len(data)} pages sauvegardées dans 'data/raw/ammc/json_web-scrapped/ammc_data_rag.json'.")