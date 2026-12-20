"""
Calcul de la population locale à partir du raster WorldPop Maroc 100 m (GeoTIFF).

Source officielle : WorldPop R2025A (2025, 100 m constrained, EPSG:4326, CC BY 4.0)
https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/MAR/v1/100m/constrained/mar_pop_2025_CN_100m_R2025A_v1.tif
À placer dans data/raw/worldpop/.
"""
import json
from datetime import datetime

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
    t = src.transform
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
        return np.nan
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
    tif_path = tifs[0]
    log.info("Raster utilisé : %s", tif_path.name)

    stats = {}
    with rasterio.open(tif_path) as src:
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
                df[f"population_{r}m"] = [
                    round(population_autour(src, la, lo, r), 1)
                    if pd.notna(la) and pd.notna(lo) else np.nan
                    for la, lo in zip(df["latitude"], df["longitude"])
                ]
            df.to_csv(chemin, index=False, encoding="utf-8-sig")
            col500 = f"population_{config.RAYONS_POPULATION_M[0]}m"
            manquants = int(df[col500].isna().sum())
            pct_nan = round(100.0 * manquants / max(len(df), 1), 2)
            log.info("%s : population ajoutée (%d NaN, %.2f %%)", nom, manquants, pct_nan)
            log.info("%s :\n%s", col500, df[col500].describe().round(0).to_string())

            coherence = {}
            if "distance_centre_km" in df.columns:
                proche = df.loc[df["distance_centre_km"] < 2.0, col500].dropna()
                loin = df.loc[df["distance_centre_km"] > 8.0, col500].dropna()
                med_p = float(proche.median()) if len(proche) else None
                med_l = float(loin.median()) if len(loin) else None
                ok_geo = (med_p is not None and med_l is not None and med_p > med_l)
                coherence = {
                    "n_moins_2km": int(len(proche)),
                    "mediane_moins_2km": round(med_p, 1) if med_p is not None else None,
                    "n_plus_8km": int(len(loin)),
                    "mediane_plus_8km": round(med_l, 1) if med_l is not None else None,
                    "coherence_centre_gt_peripherie": bool(ok_geo),
                }
                log.info("Contrôle géographique (%s) : <2km méd=%.0f (n=%d) vs >8km méd=%.0f (n=%d) -> %s",
                         nom, med_p or -1, len(proche), med_l or -1, len(loin), "PASS" if ok_geo else "CHECK")

            stats[nom] = {
                "nb_lignes": int(len(df)),
                "nan_500m": manquants,
                "pct_nan_500m": pct_nan,
                "mediane_500m": round(float(df[col500].median()), 1) if df[col500].notna().any() else None,
                "moyenne_500m": round(float(df[col500].mean()), 1) if df[col500].notna().any() else None,
                "coherence": coherence,
            }

        meta = {
            "source": "WorldPop Global 2015-2030 (R2025A, constrained 100m)",
            "fichier": tif_path.name,
            "url": config.WORLDPOP_URL,
            "annee": 2025,
            "resolution": "100 m (EPSG:4326)",
            "licence": "CC BY 4.0",
            "date_traitement": datetime.now().isoformat(timespec="seconds"),
            "taille_mo": round(tif_path.stat().st_size / (1024 * 1024), 2),
            "resultats": stats,
        }
        config.WORLDPOP_METADATA.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Métadonnées sauvegardées dans %s", config.WORLDPOP_METADATA.name)


if __name__ == "__main__":
    main()
