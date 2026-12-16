"""Fonctions de parsing, d'appariement et de calcul spatial."""
import json
import math
import re
import unicodedata
from difflib import SequenceMatcher
from urllib.parse import urljoin

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from scipy.spatial import cKDTree

try:                                   # rapidfuzz est plus rapide ; sinon on se rabat sur difflib
    from rapidfuzz import fuzz
    RAPIDFUZZ = True
except ImportError:                    # pragma: no cover
    RAPIDFUZZ = False

R_TERRE_M = 6371000.0

# Parsing d'une fiche Glovo (filtrage des bandeaux promo avant lecture de la note)

RE_PROMO = re.compile(
    r"(^\s*[-–−]\s*\d+\s*%)|(sur\s+(?:les?\s+)?(?:produits?|tout|menu))|\boffert|\bgratuit"
    r"|\d+\s*%\s*(?:de\s+)?(?:r[ée]duction|remise)|2\s*pour\s*1|1\s*achet",
    re.I,
)
RE_TEMPS = re.compile(r"^\s*\d+\s*(?:[-–]\s*\d+\s*)?min", re.I)
RE_PRIX = re.compile(r"(MAD|€|\bdhs?\b)", re.I)
RE_POURCENT_SEUL = re.compile(r"^\s*\d{1,3}\s*%\s*$")
RE_POURCENT = re.compile(r"(?<![-–−\d])(\d{1,3})\s*%")
RE_AVIS = re.compile(r"\(\s*(\d[\d\s.,]*\s*[kK]?\s*\+?)\s*\)")
RE_AVIS_SEUL = re.compile(r"^\s*\(.*\)\s*$")
LIBELLES = {"nouveau", "new", "sponsorisé", "sponsorise", "populaire", "fermé", "ferme"}


def _est_nom_possible(texte: str) -> bool:
    t = texte.strip()
    if not t or t.lower() in LIBELLES:
        return False
    if RE_PROMO.search(t) or RE_TEMPS.search(t) or RE_PRIX.search(t):
        return False
    if RE_POURCENT_SEUL.match(t) or RE_AVIS_SEUL.match(t) or re.fullmatch(r"[\d\s.,]+", t):
        return False
    return True


def convertir_avis(brut: str):
    """Convertit un compteur texte (ex: '(10k+)') en entier plancher et indicateur d'arrondi."""
    s = brut.lower().replace(" ", "")
    approx = ("k" in s) or ("+" in s)
    s = s.replace("+", "")
    try:
        if "k" in s:
            return int(round(float(s.replace("k", "").replace(",", ".")) * 1000)), approx
        chiffres = re.sub(r"\D", "", s)
        return (int(chiffres) if chiffres else None), approx
    except ValueError:
        return None, approx


def parser_fiche_glovo(parties):
    """Extrait nom, note_pct, avis_brut et indicateur promo depuis les textes d'une fiche."""
    parties = [p.strip() for p in parties if p and p.strip()]
    nom = next((p for p in parties if _est_nom_possible(p)), None)

    note = None
    for p in parties:
        if p == nom or RE_PROMO.search(p):     # le nom lui-même ("100% Burger") n'est pas une note
            continue
        m = RE_POURCENT.search(p)
        if m and 0 <= int(m.group(1)) <= 100:
            note = int(m.group(1))
            break

    avis_brut = None
    for p in parties:
        if p == nom or RE_PROMO.search(p):
            continue
        m = RE_AVIS.search(p)
        if m:
            avis_brut = m.group(1).strip()
            break
    nb, approx = convertir_avis(avis_brut) if avis_brut else (None, None)

    return {
        "nom": nom,
        "note_pct": note,
        "avis_brut": avis_brut,
        "nombre_avis_min": nb,
        "avis_approx": approx,
        "bandeau_promo": any(RE_PROMO.search(p) for p in parties),
    }


def extraire_cartes_glovo(html: str, base_url: str):
    """Renvoie la liste des fiches d'une page : un dict par lien /stores/."""
    soup = BeautifulSoup(html, "html.parser")
    vus, fiches = set(), []
    for a in soup.find_all("a", href=True):
        if "/stores/" not in a["href"]:
            continue
        url = urljoin(base_url, a["href"]).split("?")[0]
        if url in vus:
            continue
        vus.add(url)
        parties = list(a.stripped_strings)
        fiche = parser_fiche_glovo(parties)
        fiche["url_glovo"] = url
        fiche["texte_brut"] = " | ".join(parties)
        fiches.append(fiche)
    return fiches


def agreger_glovo(df: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les fiches par url_glovo en conservant l'ensemble des catégories."""
    if df.empty:
        return df
    df = df.copy()
    cats = (df.groupby("url_glovo")["categorie_glovo"]
              .apply(lambda s: ";".join(sorted(set(s.dropna())))).rename("categories_glovo"))
    premiere = df.sort_values("note_pct", na_position="last").drop_duplicates("url_glovo", keep="first")
    out = premiere.drop(columns=["categorie_glovo"]).merge(cats, on="url_glovo", how="left")
    out["cuisine_principale"] = out["categories_glovo"].str.split(";").str[0]
    return out


# =========================================================================== 2. Glovo : localisation d'une page de restaurant
def coords_valides_maroc(lat, lon, lat_lim=(27.0, 36.5), lon_lim=(-13.5, -0.9)) -> bool:
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    return lat_lim[0] <= lat <= lat_lim[1] and lon_lim[0] <= lon <= lon_lim[1]


def _parcourir(obj):
    """Parcourt récursivement un JSON et renvoie tous les dictionnaires rencontrés."""
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _parcourir(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _parcourir(v)


def extraire_localisation(html: str):
    """Extrait les coordonnées géographiques d'une page HTML via JSON-LD, meta ou regex."""
    soup = BeautifulSoup(html, "html.parser")

    # 1) données structurées JSON-LD (schema.org)
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for noeud in _parcourir(data):
            geo = noeud.get("geo")
            if isinstance(geo, dict) and coords_valides_maroc(geo.get("latitude"), geo.get("longitude")):
                adr = noeud.get("address")
                adresse = None
                if isinstance(adr, dict):
                    adresse = ", ".join(str(adr[k]) for k in ("streetAddress", "addressLocality") if adr.get(k))
                elif isinstance(adr, str):
                    adresse = adr
                return {"lat": float(geo["latitude"]), "lon": float(geo["longitude"]),
                        "adresse": adresse, "methode": "json_ld"}

    # 2) balises meta (place:location:latitude, etc.)
    lat = lon = None
    for m in soup.find_all("meta"):
        cle = (m.get("property") or m.get("name") or "").lower()
        if cle.endswith("latitude"):
            lat = m.get("content")
        elif cle.endswith("longitude"):
            lon = m.get("content")
    if coords_valides_maroc(lat, lon):
        return {"lat": float(lat), "lon": float(lon), "adresse": None, "methode": "meta"}

    # 3) dernier recours : motif "latitude": 33.5 ... "longitude": -7.6 dans le texte brut
    for m in re.finditer(r'"lat(?:itude)?"\s*:\s*"?(-?\d{1,2}\.\d+)"?', html, flags=re.I):
        suite = html[m.end(): m.end() + 120]
        m2 = re.search(r'"l(?:ng|on|ongitude)"\s*:\s*"?(-?\d{1,3}\.\d+)"?', suite, flags=re.I)
        if m2 and coords_valides_maroc(m.group(1), m2.group(1)):
            return {"lat": float(m.group(1)), "lon": float(m2.group(1)),
                    "adresse": None, "methode": "regex_texte"}
    return None


def detecter_coordonnees_generiques(df: pd.DataFrame, seuil=0.2, min_lignes=5) -> set:
    """Identifie les paires (lat, lon) répétées sur plus du seuil des fiches."""
    ok = df.dropna(subset=["lat", "lon"])
    if ok.empty:
        return set()
    paires = ok[["lat", "lon"]].round(4).value_counts()
    return {(a, b) for (a, b), n in paires.items() if n >= min_lignes and n / len(ok) > seuil}


# =========================================================================== 3. Noms et appariement
MOTS_VIDES = {"restaurant", "resto", "cafe", "snack", "le", "la", "les", "du", "de", "des", "et", "and"}


def normaliser_nom(s) -> str:
    """minuscules, sans accents ni ponctuation, sans mots génériques."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    initial = str(s)
    s = unicodedata.normalize("NFKD", initial).encode("ascii", "ignore").decode()
    if not re.search("[a-zA-Z]", s) and re.search("[ء-ي]", initial):
        return " ".join(re.findall("[ء-ي0-9]+", initial))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    mots = [m for m in s.split() if m not in MOTS_VIDES]
    return " ".join(mots)


def score_noms(a: str, b: str) -> float:
    """Similarité 0-100 entre deux noms déjà normalisés (insensible à l'ordre des mots)."""
    if not a or not b:
        return 0.0
    # Deux graphies ne différant que par les espaces, sur un nom suffisamment long.
    compact = a.replace(" ", "")
    if len(compact) >= 6 and compact == b.replace(" ", ""):
        return 100.0
    if RAPIDFUZZ:
        return float(max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b)))
    ta, tb = " ".join(sorted(a.split())), " ".join(sorted(b.split()))
    return 100.0 * max(SequenceMatcher(None, a, b).ratio(), SequenceMatcher(None, ta, tb).ratio())


def apparier_glovo_osm(glovo: pd.DataFrame, osm: pd.DataFrame, seuil=90, marge=5) -> pd.DataFrame:
    """Apparie chaque fiche Glovo au candidat OSM le plus proche dans la même ville."""
    glovo = glovo.copy().reset_index(drop=True)
    osm = osm.copy().reset_index(drop=True)
    osm["_nom_norm"] = osm["nom"].map(normaliser_nom)
    glovo["_nom_norm"] = glovo["nom"].map(normaliser_nom)

    res = {"osm_id_match": [], "nom_osm_match": [], "score_match": [], "statut_match": [],
           "lat_osm": [], "lon_osm": [], "categorie_osm_match": []}
    index_par_ville = {v: g[g["_nom_norm"] != ""] for v, g in osm.groupby("ville")}

    for _, f in glovo.iterrows():
        cand = index_par_ville.get(f["ville"])
        meilleur = None
        statut = "non_apparie"
        if cand is not None and f["_nom_norm"]:
            scores = np.array([score_noms(f["_nom_norm"], n) for n in cand["_nom_norm"]])
            ordre = np.argsort(-scores)
            if len(ordre) and scores[ordre[0]] >= seuil:
                s1 = scores[ordre[0]]
                s2 = scores[ordre[1]] if len(ordre) > 1 else 0.0
                if s1 - s2 >= marge:
                    statut, meilleur = "apparie", (cand.iloc[ordre[0]], s1)
                else:
                    statut, meilleur = "ambigu", (cand.iloc[ordre[0]], s1)
        if statut == "apparie":
            o, s = meilleur
            vals = (o["osm_id"], o["nom"], s, o["latitude"], o["longitude"], o["categorie_osm"])
        else:
            vals = (np.nan, None, meilleur[1] if meilleur else np.nan, np.nan, np.nan, None)
        for k, v in zip(["osm_id_match", "nom_osm_match", "score_match", "lat_osm", "lon_osm",
                         "categorie_osm_match"], vals):
            res[k].append(v)
        res["statut_match"].append(statut)

    out = pd.concat([glovo.drop(columns=["_nom_norm"]), pd.DataFrame(res)], axis=1)

    # un même établissement OSM ne peut correspondre qu'à une seule fiche : on garde la meilleure
    ok = out[out["statut_match"] == "apparie"]
    for osm_id, g in ok.groupby("osm_id_match"):
        if len(g) > 1:
            perdants = g.sort_values("score_match", ascending=False).index[1:]
            out.loc[perdants, ["statut_match", "osm_id_match", "lat_osm", "lon_osm"]] = ["conflit", np.nan, np.nan, np.nan]
    return out


def dedoublonner_polygones(x, y, noms_norm, est_polygone, rayon_m=30.0):
    """Élimine les polygones ayant déjà un point de même nom dans un rayon de `rayon_m`."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    est_polygone = np.asarray(est_polygone, bool)
    garder = np.ones(len(x), bool)
    idx_pts = np.where(~est_polygone)[0]
    if len(idx_pts) == 0:
        return garder
    arbre = cKDTree(np.c_[x[idx_pts], y[idx_pts]])
    for i in np.where(est_polygone)[0]:
        if not noms_norm[i]:
            continue
        for j in arbre.query_ball_point([x[i], y[i]], r=rayon_m):
            if noms_norm[idx_pts[j]] == noms_norm[i]:
                garder[i] = False
                break
    return garder


# =========================================================================== 4. Géométrie et variables spatiales
def projeter_local(lat, lon, lat0):
    """Projection plane locale (en mètres) autour de la latitude de référence `lat0`."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = R_TERRE_M * np.radians(lon) * math.cos(math.radians(lat0))
    y = R_TERRE_M * np.radians(lat)
    return np.c_[x, y]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(lambda v: np.radians(np.asarray(v, float)), (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def compter_voisins(cibles_xy, univers_xy, rayon_m, idx_self=None):
    """Compte les voisins dans `rayon_m` en excluant l'établissement lui-même (`idx_self`)."""
    cibles_xy, univers_xy = np.asarray(cibles_xy, float), np.asarray(univers_xy, float)
    if len(univers_xy) == 0 or len(cibles_xy) == 0:
        return np.zeros(len(cibles_xy), int)
    n = cKDTree(univers_xy).query_ball_point(cibles_xy, r=rayon_m, return_length=True)
    n = np.asarray(n, int)
    if idx_self is not None:
        n = n - (np.asarray(idx_self) >= 0).astype(int)
    return n


def densite_par_categorie(cibles_xy, cibles_cat, idx_self, univers_xy, univers_cat, rayon_m):
    """Comme compter_voisins, mais uniquement parmi les éléments de la même catégorie. NaN si catégorie inconnue."""
    cibles_xy, univers_xy = np.asarray(cibles_xy, float), np.asarray(univers_xy, float)
    cibles_cat, univers_cat = np.asarray(cibles_cat, object), np.asarray(univers_cat, object)
    idx_self = np.asarray(idx_self)
    out = np.full(len(cibles_xy), np.nan)
    for cat in {c for c in cibles_cat if isinstance(c, str)}:
        sous = np.where(univers_cat == cat)[0]
        pos_dans_sous = {int(g): k for k, g in enumerate(sous)}
        cibles = np.where(cibles_cat == cat)[0]
        if len(sous) == 0:
            out[cibles] = 0
            continue
        n = np.asarray(cKDTree(univers_xy[sous]).query_ball_point(cibles_xy[cibles], r=rayon_m, return_length=True), float)
        for k, i in enumerate(cibles):
            if idx_self[i] >= 0 and int(idx_self[i]) in pos_dans_sous:
                n[k] -= 1
        out[cibles] = n
    return out


def distance_min_km(cibles_xy, pois_xy):
    """Distance euclidienne projetée (km) au POI le plus proche (NaN si aucun POI)."""
    cibles_xy, pois_xy = np.asarray(cibles_xy, float), np.asarray(pois_xy, float)
    if len(pois_xy) == 0:
        return np.full(len(cibles_xy), np.nan)
    d, _ = cKDTree(pois_xy).query(cibles_xy)
    return d / 1000.0


# =========================================================================== 5. Population (raster WorldPop)
def somme_pop_rayon(tableau, lon0, lat0, dlon, dlat, lat_pt, lon_pt, rayon_m):
    """Somme des valeurs raster dans un rayon `rayon_m` autour de `(lat_pt, lon_pt)`."""
    t = np.asarray(tableau, float)
    lignes, colonnes = np.indices(t.shape)
    lat_c = lat0 - (lignes + 0.5) * dlat
    lon_c = lon0 + (colonnes + 0.5) * dlon
    d_km = haversine_km(lat_pt, lon_pt, lat_c, lon_c)
    masque = (d_km * 1000.0 <= rayon_m) & np.isfinite(t) & (t >= 0)
    return float(t[masque].sum()) if masque.any() else float("nan")
