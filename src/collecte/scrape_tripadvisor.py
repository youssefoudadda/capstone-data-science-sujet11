import os, time, random
import requests
from bs4 import BeautifulSoup
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0",
    "Accept-Language": "fr-FR,fr;q=0.9",
}

CITY_URLS = {
    "Casablanca": "https://www.tripadvisor.fr/Restaurants-g293732-Casablanca_Casablanca_Settat.html",
    "Rabat": "https://www.tripadvisor.fr/Restaurants-g293736-Rabat_Rabat_Sale_Kenitra.html",
    "Marrakech": "https://www.tripadvisor.fr/Restaurants-g293734-Marrakech_Marrakech_Safi.html",
}

records = []
session = requests.Session()
session.headers.update(HEADERS)

for ville, base_url in CITY_URLS.items():
    for offset in range(0, 150, 30):  # 30 restaurants par page
        url = base_url if offset == 0 else base_url.replace("-Casablanca", f"-oa{offset}-Casablanca")
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                print(f"⚠️ TripAdvisor [{ville}] HTTP {resp.status_code} (anti-bot possible)")
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            items = soup.select("[data-test*='list_item'], .result-card")
            if not items:
                break

            for item in items:
                name_el = item.select_one("a[href*='Restaurant_Review']")
                rev_el = item.select_one("[data-test='review_count'], .reviewCount")
                price_el = item.select_one("[data-test='price_range'], .price_range")
                if not name_el:
                    continue

                nb_avis = "".join(c for c in (rev_el.get_text() if rev_el else "") if c.isdigit())
                records.append({
                    "nom": name_el.get_text(strip=True),
                    "ville": ville,
                    "nombre_avis": int(nb_avis) if nb_avis else 0,
                    "gamme_prix": price_el.get_text().count("€") if price_el else 2,
                    "source": "TripAdvisor",
                })
            print(f"✅ TripAdvisor {ville} offset={offset} : {len(items)} fiches")
        except requests.RequestException as e:
            print(f"⚠️ Erreur : {e}")
            break

        time.sleep(random.uniform(2.0, 4.0))

df_ta = pd.DataFrame(records).drop_duplicates(subset=["nom", "ville"])
df_ta.to_csv("data/raw/tripadvisor_raw.csv", index=False, encoding="utf-8-sig")
print(f"\n💾 Sauvegardé : data/raw/tripadvisor_raw.csv ({len(df_ta)} fiches)")