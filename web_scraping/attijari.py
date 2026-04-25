import requests
from bs4 import BeautifulSoup
import json


def scrape_wafa_data(urls):
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
    }

    results = []

    for url in urls:
        try:
            # On ignore la vérification SSL comme précédemment pour éviter les erreurs local issuer
            response = requests.get(url, headers=headers, verify=False, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Logique spécifique par domaine
            if "attijariwafa" in url:
                # Souvent le texte est dans une div de classe 'content' ou 'main'
                content_area = soup.find('div', class_='terms-conditions') or soup.find('main')
                title = "Conditions Générales Attijari"
            elif "wafagestion" in url:
                # Pour Wafa Gestion, on cherche la zone pédagogique
                content_area = soup.find('div', class_='field--name-body') or soup.find('article')
                title = soup.find('h1').get_text(strip=True) if soup.find(
                    'h1') else "Comprendre l'épargne - Wafa Gestion"

            if content_area:
                text = content_area.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)  # Fallback

            results.append({
                "url": url,
                "title": title,
                "content": text,
                "metadata": {"source": "Groupe AWB", "type": "Legal/Pedagogique"}
            })
            print(f"Réussi : {url}")

        except Exception as e:
            print(f"Erreur sur {url}: {e}")

    return results


urls = [
    "https://attijarinet.attijariwafa.com/particulier/static/conditions-generales",
    "https://www.wafagestion.com/fr/comprendre-pour-mieux-%C3%A9pargner/comprendre"
]

data_awb = scrape_wafa_data(urls)

# Sauvegarde pour votre visualisation ou ingestion
with open('../data/raw/attijari/json_web_scrapped/attijari_data_rag.json', 'w', encoding='utf-8') as f:
    json.dump(data_awb, f, ensure_ascii=False, indent=4)