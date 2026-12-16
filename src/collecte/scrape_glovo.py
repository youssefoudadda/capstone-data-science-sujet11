"""
Phase 2 - Collecte des données Glovo (Web Scraping avec BeautifulSoup)
Récupère les restaurants réels par ville et par catégorie de cuisine.
"""

import os
import re
import time
import random
import requests
from bs4 import BeautifulSoup
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9",
}

VILLES = ["casablanca", "rabat", "marrakech"]

CUISINE_LABELS = {
    "asiatique": "Asiatique",
    "boulangerie": "Boulangerie & Pâtisserie",
    "burgers": "Burgers",
    "creme-glacee": "Glaces & Desserts",
    "fruits-de-mer": "Fruits de mer",
    "grillades": "Grillades & Viandes",
    "indien": "Indien",
    "international": "International",
    "italien": "Italien",
    "libanais": "Libanais",
    "marocain": "Marocain traditionnel",
    "pates": "Pâtes",
    "petit-dej": "Petit-déjeuner",
    "pizza": "Pizza",
    "poulet": "Poulet",
    "sain": "Healthy & Salades",
    "sandwichs": "Sandwichs",
    "snacks": "Snacks",
    "sucre": "Sucré & Pâtisserie",
    "sushi": "Japonais & Sushi",
    "tacos": "Tacos",
    "the-et-cafe": "Café & Thé",
    "vegetarien": "Végétarien",
}


def parse_rating(text: str):
    """Extrait le pourcentage (ex: '94%') et le convertit en note /5."""
    m = re.search(r"(\d{1,3})\s*%", text)
    if not m:
        return None, None
    pct = int(m.group(1))
    note_5 = round(1.0 + 4.0 * (pct / 100.0), 2)
    return pct, note_5


def parse_reviews(text: str):
    """Extrait le volume d'avis (ex: '(10k+)' -> 10000, '(320)' -> 320)."""
    m = re.search(r"\(([^)]+)\)", text)
    if not m:
        return None
    raw = m.group(1).lower().replace("+", "").strip()
    try:
        if "k" in raw:
            return int(float(raw.replace("k", "")) * 1000)
        return int(re.sub(r"\D", "", raw)) if re.search(r"\d", raw) else None
    except ValueError:
        return None


def get_city_categories(session, ville):
    """Découvre dynamiquement les liens de sous-catégories d'une ville."""
    url = f"https://glovoapp.com/fr/ma/{ville}/categories/restaurants_1"
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return []
    except requests.RequestException as e:
        print(f"   ⚠️ Erreur réseau pour {ville} : {e}")
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    cat_urls = sorted(set(
        a["href"] for a in soup.find_all("a", href=True)
        if "/categories/restaurants_1?type=" in a["href"]
    ))
    return cat_urls


def scrape_cards(soup, ville, cuisine_label):
    """Extrait les fiches restaurants d'une page BeautifulSoup."""
    rows = []
    cards = [a for a in soup.find_all("a", href=True) if "/stores/" in a["href"]]
    for card in cards:
        full_text = card.get_text(" | ", strip=True)
        parts = [p.strip() for p in full_text.split("|") if p.strip()]
        if not parts:
            continue
        nom = parts[0]
        pct, note_5 = parse_rating(full_text)
        nb_avis = parse_reviews(full_text)
        rows.append({
            "nom": nom,
            "ville": ville.capitalize(),
            "type_cuisine": cuisine_label,
            "note_pct": pct,
            "note_moyenne": note_5,
            "nombre_avis": nb_avis,
            "livraison": 1,
            "url_glovo": "https://glovoapp.com" + card["href"],
            "source": "Glovo",
        })
    return rows


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    all_records = []

    for ville in VILLES:
        print(f"\n🔎 Collecte Glovo pour {ville.capitalize()}...")
        cat_urls = get_city_categories(session, ville)
        print(f"   {len(cat_urls)} catégories détectées")

        for href in cat_urls:
            slug_part = href.split("type=")[-1].split("_")[0]
            cuisine_label = CUISINE_LABELS.get(slug_part, slug_part.capitalize())

            for page in range(1, 4):
                url = f"https://glovoapp.com{href}&page={page}"
                try:
                    resp = session.get(url, timeout=15)
                    if resp.status_code != 200:
                        break
                    soup = BeautifulSoup(resp.text, "html.parser")
                    rows = scrape_cards(soup, ville, cuisine_label)
                    if not rows:
                        break
                    all_records.extend(rows)
                except requests.RequestException:
                    break
                time.sleep(random.uniform(0.3, 0.7))

        # Sauvegarde incrémentale après chaque ville
        if all_records:
            df_tmp = pd.DataFrame(all_records).drop_duplicates(subset=["nom", "ville"], keep="first")
            df_tmp.to_csv("data/raw/glovo_raw.csv", index=False, encoding="utf-8-sig")
            print(f"   💾 Sauvegarde intermédiaire : {len(df_tmp)} restaurants")

    df = pd.DataFrame(all_records)
    if not df.empty:
        df = df.drop_duplicates(subset=["url_glovo", "type_cuisine"])
        df = df.drop_duplicates(subset=["nom", "ville"], keep="first")

    out_path = "data/raw/glovo_raw.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 Sauvegardé : {out_path} ({len(df)} restaurants uniques)")


if __name__ == "__main__":
    main()
