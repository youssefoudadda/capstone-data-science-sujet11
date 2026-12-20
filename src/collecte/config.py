"""Paramètres et chemins du pipeline de collecte."""
from pathlib import Path
import json
import math

# --------------------------------------------------------------------------- chemins
RACINE = Path(__file__).resolve().parents[2]
DATA_RAW = RACINE / "data" / "raw"
DATA_PROCESSED = RACINE / "data" / "processed"
LOGS = RACINE / "logs"

GLOVO_PARTS = DATA_RAW / "glovo" / "parts"          # un fichier par (ville, catégorie)
GLOVO_HTML = DATA_RAW / "glovo" / "html"            # pages brutes (option --save-html)
GLOVO_RAW = DATA_RAW / "glovo_raw.csv"
GLOVO_LOCALISATIONS = DATA_RAW / "glovo_locations.csv"

OSM_SHP_DIR = DATA_RAW / "osm_maroc"                # shapefiles Geofabrik décompressés
OSM_RESTAURANTS = DATA_RAW / "osm_restaurants.csv"
OSM_POIS = DATA_RAW / "pois_osm.csv"
OSM_FCLASS_COUNTS = DATA_RAW / "osm_fclass_counts.csv"
OSM_METADATA = DATA_RAW / "osm_metadata.json"

OVERTURE_RELEASE = "2026-12-16.0"
OVERTURE_RESTAURANTS = DATA_RAW / "overture_restaurants.csv"
OVERTURE_METADATA = DATA_RAW / "overture_metadata.json"

WORLDPOP_DIR = DATA_RAW / "worldpop"                # dossier raster GeoTIFF WorldPop
WORLDPOP_URL = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/MAR/v1/100m/constrained/mar_pop_2025_CN_100m_R2025A_v1.tif"
WORLDPOP_METADATA = DATA_RAW / "worldpop_metadata.json"

# Paramètres HTTP
CONTACT = "oudadda.youssef.eleve@ehtp.ac.ma"
USER_AGENT = f"EHTP-DS-capstone/1.0 (projet academique; contact: {CONTACT})"

DELAI_MIN_S = 1.0          # délai minimal entre deux requêtes (s)
DELAI_MAX_S = 2.0
TIMEOUT_S = 30
MAX_ESSAIS = 4             # tentatives sur erreur 429 / 5xx

# Glovo : 3 métropoles pilotes pour 01_scrape_glovo.py (les 31 villes sont dans VILLES_PROJET)
GLOVO_BASE = "https://glovoapp.com"
GLOVO_PAGE_CATEGORIES = "/fr/ma/{ville}/categories/restaurants_1"
VILLES_GLOVO = ["casablanca", "rabat", "marrakech"]
MAX_PAGES = 20

CUISINE_LABELS = {
    "asiatique": "Asiatique", "boulangerie": "Boulangerie & Pâtisserie", "burgers": "Burgers",
    "creme-glacee": "Glaces & Desserts", "fruits-de-mer": "Fruits de mer",
    "grillades": "Grillades & Viandes", "indien": "Indien", "international": "International",
    "italien": "Italien", "libanais": "Libanais", "marocain": "Marocain traditionnel",
    "pates": "Pâtes", "petit-dej": "Petit-déjeuner", "pizza": "Pizza", "poulet": "Poulet",
    "sain": "Healthy & Salades", "sandwichs": "Sandwichs", "snacks": "Snacks",
    "sucre": "Sucré & Pâtisserie", "sushi": "Japonais & Sushi", "tacos": "Tacos",
    "the-et-cafe": "Café & Thé", "vegetarien": "Végétarien", "chawarma": "Chawarma",
}

# Emprises géographiques (lat_min, lon_min, lat_max, lon_max)
ZONES = {
    "Casablanca": (33.48, -7.75, 33.66, -7.45),
    "Rabat":      (33.90, -6.92, 34.08, -6.75),
    "Marrakech":  (31.55, -8.10, 31.70, -7.90),
    "Tanger":     (35.70, -5.92, 35.82, -5.73),
    "Agadir":     (30.36, -9.65, 30.48, -9.50),
    "Fes":        (33.97, -5.08, 34.09, -4.93),
}
VILLES_PROJET = list(ZONES)

CENTRES_VILLES = {
    "Casablanca": (33.5900, -7.6150), "Rabat": (34.0180, -6.8360),
    "Marrakech": (31.6350, -7.9950), "Tanger": (35.7745, -5.8040),
    "Agadir": (30.4202, -9.5982), "Fes": (34.0331, -5.0003),
}

# Fenêtres d'étude complémentaires autour des chefs-lieux (12 km de côté)
for repere in json.loads(Path(__file__).with_name("centres_extension.json").read_text(encoding="utf8")):
    ville = repere["slug"].capitalize()
    lat, lon = repere["lat"], repere["lon"]
    CENTRES_VILLES[ville] = (lat, lon)
    dy = 6 / 111.32
    dx = dy / math.cos(math.radians(lat))
    ZONES[ville] = (lat - dy, lon - dx, lat + dy, lon + dx)
    VILLES_PROJET.append(ville)

CRS_METRIQUE = "EPSG:32629"   # UTM 29N (mètres)
MAROC_LAT = (27.0, 36.5)
MAROC_LON = (-13.5, -0.9)

# Classes OSM retenues (Geofabrik)
CLASSES_RESTAURANT = ["restaurant", "fast_food", "cafe", "bakery"]
CLASSES_UNIVERSITE = ["university", "college"]
CLASSES_POLE_ACTIVITE = ["bank", "mall", "department_store", "town_hall", "courthouse", "post_office"]

# Seuils d'appariement et rayons d'analyse
SEUIL_MATCH = 95
MARGE_AMBIGUITE = 5
RAYON_CONCURRENCE_M = 500
RAYONS_POPULATION_M = (500, 1000)
