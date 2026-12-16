"""
Calcul optionnel de la population locale à partir d'un raster WorldPop (GeoTIFF).

Prérequis : télécharger le raster Maroc 100 m (EPSG:4326, ex. mar_ppp_2020_UNadj.tif)
depuis https://hub.worldpop.org/ et le placer dans data/raw/worldpop/.
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import config
import logique
import outils

FICHIERS = ["restaurants_modelisation.csv", "restaurants_osm_univers.csv"]


def population_autour(src, lat, lon, rayon_m):
    """Somme des habitants dans le rayon, en ne lisant que la petite fenêtre utile du raster."""
    t = src.transform                       # raster orienté nord : t.a = taille pixel en lon, t.e = -taille pixel en lat
    dlon, dlat = t.a, -t.e
    marge_lat = rayon_m / 111320.0
    marge_lon = rayon_m / (111320.0 * np.cos(np.radians(lat)))
    col0 = int(np.floor((lon - marge_lon - t.c) / dlon)) - 1
    col1 = int(np.ceil((lon + marge_lon - t.c) / dlon)) + 1
    lig0 = int(np.floor((t.f - (lat + marge_lat)) / dlat)) - 1
    lig1 = int(np.ceil((t.f - (lat - marge_lat)) / dlat)) + 1
    col0, lig0 = max(col0, 0), max(lig0, 0)
    col1, lig1 = min(col1, src.width), min(lig1, src.height)
    if col1 <= col0 or lig1 <= lig0:
        return np.nan                       # point hors du raster
    tab = src.read(1, window=Window(col0, lig0, col1 - col0, lig1 - lig0)).astype(float)
    if src.nodata is not None:
        tab[tab == src.nodata] = np.nan
    return logique.somme_pop_rayon(tab, t.c + col0 * dlon, t.f - lig0 * dlat, dlon, dlat, lat, lon, rayon_m)


def main():
    log = outils.creer_logger("05_add_population")
    tifs = sorted(config.WORLDPOP_DIR.glob("*.tif"))
    if not tifs:
        log.error("Aucun fichier .tif dans %s.\nTéléchargez le raster WorldPop du Maroc (voir l'en-tête de ce script).",
                  config.WORLDPOP_DIR)
        return
    log.info("Raster utilisé : %s", tifs[0].name)

    with rasterio.open(tifs[0]) as src:
        log.info("CRS du raster : %s | taille de pixel : %s", src.crs, src.res)
        if src.crs is None or src.crs.to_epsg() != 4326:
            log.error("Ce script suppose un raster en EPSG:4326 (lon/lat). CRS trouvé : %s", src.crs)
            return
        for nom in FICHIERS:
            chemin = config.DATA_PROCESSED / nom
            if not chemin.exists():
                log.warning("Fichier absent, ignoré : %s", chemin.name)
                continue
            df = pd.read_csv(chemin)
            for r in config.RAYONS_POPULATION_M:
                df[f"population_{r}m"] = [population_autour(src, la, lo, r) for la, lo in zip(df["latitude"], df["longitude"])]
            df.to_csv(chemin, index=False, encoding="utf-8-sig")
            manquants = df[f"population_{config.RAYONS_POPULATION_M[0]}m"].isna().sum()
            log.info("%s : population ajoutée (%d points hors raster ou sans donnée)", nom, manquants)
            log.info("population_%dm :\n%s", config.RAYONS_POPULATION_M[0],
                     df[f"population_{config.RAYONS_POPULATION_M[0]}m"].describe().round(0).to_string())
    log.info("Contrôle : les valeurs doivent varier selon les quartiers (centre dense vs périphérie).")


if __name__ == "__main__":
    main()
