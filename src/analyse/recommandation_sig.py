"""Moteur SIG d'aide à la décision pour l'implantation d'un restaurant."""
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RACINE = Path(__file__).resolve().parents[2]
COLLECTE_DIR = RACINE / "src" / "collecte"
if str(COLLECTE_DIR) not in sys.path:
    sys.path.insert(0, str(COLLECTE_DIR))

import config  # noqa: E402
import logique  # noqa: E402

POIDS_DEFAUT = {
    "concurrence_directe": 0.30,
    "demande_population": 0.20,
    "poles_activite": 0.20,
    "universites": 0.15,
    "vitalite_urbaine": 0.15,
}


def _score_min_max(serie: pd.Series) -> pd.Series:
    """Normalise une série en [0, 1] où les grandes valeurs donnent 1."""
    s = serie.astype(float)
    valide = s.dropna()
    if valide.empty or valide.max() == valide.min():
        return pd.Series(0.5, index=s.index) if not valide.empty else pd.Series(np.nan, index=s.index)
    return (s - valide.min()) / (valide.max() - valide.min())


def _estimer_population_500m(cibles_xy: np.ndarray, o_xy: np.ndarray, pop_osm: np.ndarray) -> np.ndarray:
    """Interpolation inverse-distance (k=3) de population_500m depuis les établissements OSM."""
    valides = np.isfinite(pop_osm)
    if not valides.any() or len(cibles_xy) == 0:
        return np.full(len(cibles_xy), np.nan)
    xy_v = o_xy[valides]
    p_v = pop_osm[valides]
    k = min(3, len(xy_v))
    dists, idxs = cKDTree(xy_v).query(cibles_xy, k=k)
    if k == 1:
        return p_v[idxs].astype(float)
    poids = 1.0 / np.maximum(dists, 25.0)
    return (poids * p_v[idxs]).sum(axis=1) / poids.sum(axis=1)


def generer_polygone_chalandise(lat: float, lon: float, rayon_m: float = 500.0,
                                n_points: int = 36) -> List[List[float]]:
    """Calcule les sommets [[lon, lat], ...] d'une zone de chalandise circulaire."""
    coords = []
    lat_rad = math.radians(lat)
    d_lat = rayon_m / logique.R_TERRE_M
    cos_lat = max(math.cos(lat_rad), 1e-6)
    for k in range(n_points + 1):
        ang = 2.0 * math.pi * (k % n_points) / n_points
        p_lat = lat + math.degrees(d_lat * math.sin(ang))
        p_lon = lon + math.degrees((d_lat * math.cos(ang)) / cos_lat)
        coords.append([round(p_lon, 6), round(p_lat, 6)])
    return coords


def _score_min_max_inverse(serie: pd.Series) -> pd.Series:
    """Normalise une série en [0, 1] où les petites valeurs donnent 1."""
    s = serie.astype(float)
    valide = s.dropna()
    if valide.empty or valide.max() == valide.min():
        return pd.Series(0.5, index=s.index) if not valide.empty else pd.Series(np.nan, index=s.index)
    return 1.0 - (s - valide.min()) / (valide.max() - valide.min())


def _score_vitalite(densite_totale: pd.Series) -> pd.Series:
    """
    Favorise une vitalité urbaine modérée (présence de flux commercial sans
    hyper-saturation) : pic autour du 65e percentile de la ville.
    """
    s = densite_totale.astype(float)
    if s.max() == 0:
        return pd.Series(0.5, index=s.index)
    cible = max(float(s.quantile(0.65)), 1.0)
    ecart_max = max(float((s - cible).abs().max()), 1.0)
    return 1.0 - (s - cible).abs() / ecart_max


def calculer_grille_opportunite(
    osm_df: pd.DataFrame,
    pois_df: pd.DataFrame,
    ville: str,
    categorie_cible: str = "restaurant",
    pas_m: float = 500.0,
    poids: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Évalue une grille régulière de points candidats dans l'enveloppe urbaine OSM."""
    poids_util = dict(POIDS_DEFAUT if poids is None else poids)
    o = osm_df[osm_df["ville"] == ville].copy()
    if o.empty:
        return pd.DataFrame()

    lat0, lon0 = config.CENTRES_VILLES.get(ville, (float(o["latitude"].mean()), float(o["longitude"].mean())))
    o_xy = logique.projeter_local(o["latitude"], o["longitude"], lat0)

    # Grille régulière dans l'emprise réelle des établissements OSM de la ville
    x_min, y_min = o_xy.min(axis=0)
    x_max, y_max = o_xy.max(axis=0)
    xs = np.arange(x_min, x_max + pas_m * 0.5, pas_m)
    ys = np.arange(y_min, y_max + pas_m * 0.5, pas_m)
    gx, gy = np.meshgrid(xs, ys)
    cand_xy = np.c_[gx.ravel(), gy.ravel()]

    # Filtrer pour rester dans le tissu urbain actif (évite mer, zones rurales vides)
    actifs = logique.compter_voisins(cand_xy, o_xy, 1000.0) > 0
    cand_xy = cand_xy[actifs]
    if len(cand_xy) == 0:
        return pd.DataFrame()

    # Retour en WGS84 (inverse de projeter_local)
    cand_lat = np.degrees(cand_xy[:, 1] / logique.R_TERRE_M)
    cand_lon = np.degrees(cand_xy[:, 0] / (logique.R_TERRE_M * math.cos(math.radians(lat0))))

    dens_tot = logique.compter_voisins(cand_xy, o_xy, config.RAYON_CONCURRENCE_M)
    o_cat = o["categorie_osm"].astype(str).str.contains(categorie_cible, regex=False).values
    dens_dir = logique.compter_voisins(cand_xy, o_xy[o_cat], config.RAYON_CONCURRENCE_M) if o_cat.any() else np.zeros(len(cand_xy), int)

    p_ville = pois_df[pois_df["ville"] == ville]
    p_univ = p_ville[p_ville["type_poi"] == "universite"]
    p_pole = p_ville[p_ville["type_poi"] == "pole_activite"]

    u_xy = logique.projeter_local(p_univ["latitude"], p_univ["longitude"], lat0) if len(p_univ) else np.zeros((0, 2))
    a_xy = logique.projeter_local(p_pole["latitude"], p_pole["longitude"], lat0) if len(p_pole) else np.zeros((0, 2))

    dist_univ = logique.distance_min_km(cand_xy, u_xy)
    dist_pole = logique.distance_min_km(cand_xy, a_xy)
    dist_centre = logique.haversine_km(cand_lat, cand_lon, lat0, lon0)
    if "population_500m" in o.columns and o["population_500m"].notna().any():
        pop_500 = _estimer_population_500m(cand_xy, o_xy, pd.to_numeric(o["population_500m"], errors="coerce").values)
    else:
        pop_500 = np.full(len(cand_xy), np.nan)

    grille = pd.DataFrame({
        "ville": ville,
        "latitude": np.round(cand_lat, 6),
        "longitude": np.round(cand_lon, 6),
        "densite_totale_500m": dens_tot,
        "densite_directe_500m": dens_dir,
        "population_500m": np.round(pop_500, 0),
        "distance_universite_km": np.round(dist_univ, 3),
        "distance_pole_activite_km": np.round(dist_pole, 3),
        "distance_centre_km": np.round(dist_centre, 3),
    })

    # Scores unitaires (0..1) ; si un critère est entièrement NaN dans la ville, on renormalise les poids
    composantes = {
        "concurrence_directe": _score_min_max_inverse(grille["densite_directe_500m"]),
        "demande_population": _score_min_max(grille["population_500m"]),
        "poles_activite": _score_min_max_inverse(grille["distance_pole_activite_km"]),
        "universites": _score_min_max_inverse(grille["distance_universite_km"]),
        "vitalite_urbaine": _score_vitalite(grille["densite_totale_500m"]),
    }

    score_num = pd.Series(0.0, index=grille.index)
    poids_total = pd.Series(0.0, index=grille.index)
    for cle, s in composantes.items():
        w = max(float(poids_util.get(cle, 0.0)), 0.0)
        valide = s.notna()
        score_num[valide] += w * s[valide]
        poids_total[valide] += w

    grille["score_opportunite"] = np.where(poids_total > 0, np.round(100.0 * score_num / poids_total, 1), 0.0)
    grille = grille.sort_values(
        ["score_opportunite", "densite_directe_500m", "distance_centre_km"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    grille["rang_implantation"] = np.arange(1, len(grille) + 1)
    return grille


def calculer_features_point(
    lat: float,
    lon: float,
    ville: str,
    categorie_osm: str,
    cuisine_principale: Optional[str],
    osm_df: pd.DataFrame,
    pois_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calcule les variables spatiales pré-ouverture pour un point (lat, lon)."""
    o = osm_df[osm_df["ville"] == ville]
    lat0, lon0 = config.CENTRES_VILLES.get(ville, (lat, lon))
    cible_xy = logique.projeter_local([lat], [lon], lat0)

    if len(o):
        o_xy = logique.projeter_local(o["latitude"], o["longitude"], lat0)
        dens_tot = int(logique.compter_voisins(cible_xy, o_xy, config.RAYON_CONCURRENCE_M)[0])
        o_cat = (o["categorie_osm"].astype(str) == categorie_osm).values
        dens_cat = int(logique.compter_voisins(cible_xy, o_xy[o_cat], config.RAYON_CONCURRENCE_M)[0]) if o_cat.any() else 0
        if "population_500m" in o.columns and o["population_500m"].notna().any():
            pop_500 = float(_estimer_population_500m(
                cible_xy, o_xy, pd.to_numeric(o["population_500m"], errors="coerce").values
            )[0])
        else:
            pop_500 = float("nan")
    else:
        dens_tot, dens_cat, pop_500 = 0, 0, float("nan")

    p_ville = pois_df[pois_df["ville"] == ville]
    p_univ = p_ville[p_ville["type_poi"] == "universite"]
    p_pole = p_ville[p_ville["type_poi"] == "pole_activite"]

    u_xy = logique.projeter_local(p_univ["latitude"], p_univ["longitude"], lat0) if len(p_univ) else np.zeros((0, 2))
    a_xy = logique.projeter_local(p_pole["latitude"], p_pole["longitude"], lat0) if len(p_pole) else np.zeros((0, 2))

    dist_univ = float(logique.distance_min_km(cible_xy, u_xy)[0])
    dist_pole = float(logique.distance_min_km(cible_xy, a_xy)[0])
    dist_centre = float(logique.haversine_km([lat], [lon], lat0, lon0)[0])
    log_pop = float(np.log1p(max(pop_500, 0.0))) if np.isfinite(pop_500) else float("nan")
    conc_1k = float(1000.0 * dens_tot / (max(pop_500, 0.0) + 100.0)) if np.isfinite(pop_500) else float("nan")

    return pd.DataFrame([{
        "densite_concurrents_500m": dens_tot,
        "densite_meme_categorie_osm_500m": dens_cat,
        "distance_universite_km": dist_univ,
        "distance_pole_activite_km": dist_pole,
        "distance_centre_km": dist_centre,
        "ratio_meme_categorie_500m": dens_cat / (dens_tot + 1.0),
        "log_densite_concurrents": float(np.log1p(dens_tot)),
        "proximite_centre_inv": 1.0 / (1.0 + max(dist_centre, 0.0)),
        "population_500m": round(pop_500, 1) if np.isfinite(pop_500) else np.nan,
        "log_population_500m": log_pop,
        "concurrents_par_1000hab": conc_1k,
        "categorie_osm_match": categorie_osm,
        "ville": ville,
        "cuisine_principale": cuisine_principale if cuisine_principale else np.nan,
    }])
