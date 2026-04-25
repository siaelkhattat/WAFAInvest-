import json

# Charger les données depuis le fichier JSON généré
with open('../data/raw/attijari/json_web_scrapped/attijari_data_rag.json', 'r', encoding='utf-8') as f:
    extracted_data = json.load(f)

# Nom du fichier de sortie "humainement lisible"
output_file = "Resultat/att.txt"

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("="*50 + "\n")
    f.write("RÉSUMÉ DE L'EXTRACTION AMMC POUR RAG\n")
    f.write("="*50 + "\n\n")

    for idx, entry in enumerate(extracted_data, 1):
        f.write(f"PAGE N°{idx}\n")
        f.write(f"TITRE : {entry['title']}\n")
        f.write(f"URL   : {entry['url']}\n")
        f.write("-" * 30 + "\n")
        f.write("CONTENU EXTRAIT :\n")
        f.write(f"{entry['content']}\n")
        f.write("\n" + "="*50 + "\n\n")

print(f"La visualisation a été générée dans : {output_file}")