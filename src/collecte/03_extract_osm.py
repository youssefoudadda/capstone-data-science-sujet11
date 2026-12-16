"""Extraction des établissements et POI OpenStreetMap depuis les shapefiles Geofabrik."""
import json
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd

import config
import logique
import outils


def assigner_ville(lat, lon):
    ville = np.full(len(lat), None, dtype=object)
    for nom, (la0, lo0, la1, lo1) in config.ZONES.items():
        m = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1) & (ville == None)  # noqa: E711
        ville[m] = nom
    return ville


def lire_couche(chemin, est_polygone, bbox, log):
    if not chemin.exists():
        log.warning("Couche absente : %s", chemin.name)
        return None
    gdf = gpd.read_file(chemin, bbox=bbox)
    log.info("%s : %d objets dans la zone des villes", chemin.name, len(gdf))
    if gdf.empty:
        return gdf
    if est_polygone:       # centroïde calculé en projection métrique, puis retour en lon/lat
        gdf = gdf.to_crs(config.CRS_METRIQUE)
        gdf["geometry"] = gdf.geometry.centroid
        gdf = gdf.to_crs(4326)
    gdf["longitude"] = gdf.geometry.x
    gdf["latitude"] = gdf.geometry.y
    gdf["source_geom"] = "polygone" if est_polygone else "point"
    return gdf[["osm_id", "name", "fclass", "longitude", "latitude", "source_geom"]]


def main():
    log = outils.creer_logger("03_extract_osm")
    points = config.OSM_SHP_DIR / "gis_osm_pois_free_1.shp"
    polys = config.OSM_SHP_DIR / "gis_osm_pois_a_free_1.shp"
    if not points.exists():
        log.error("Fichier introuvable : %s\nDécompressez le zip Geofabrik dans %s", points, config.OSM_SHP_DIR)
        return

    la = [z[0] for z in config.ZONES.values()] + [z[2] for z in config.ZONES.values()]
    lo = [z[1] for z in config.ZONES.values()] + [z[3] for z in config.ZONES.values()]
    bbox = (min(lo), min(la), max(lo), max(la))                 # (minx, miny, maxx, maxy) = (lon, lat, lon, lat)

    couches = [lire_couche(points, False, bbox, log), lire_couche(polys, True, bbox, log)]
    tout = pd.concat([c for c in couches if c is not None and len(c)], ignore_index=True)
    tout = tout.rename(columns={"name": "nom", "fclass": "categorie_osm"})
    tout["ville"] = assigner_ville(tout["latitude"].values, tout["longitude"].values)
    tout = tout[tout["ville"].isin(config.VILLES_PROJET)].copy()
    tout["source"] = "OpenStreetMap / Geofabrik"
    tout["date_collecte"] = datetime.now().date().isoformat()

    # Classes présentes dans le fichier source
    comptes = tout.groupby(["categorie_osm", "source_geom"]).size().unstack(fill_value=0)
    config.OSM_FCLASS_COUNTS.parent.mkdir(parents=True, exist_ok=True)
    comptes.to_csv(config.OSM_FCLASS_COUNTS, encoding="utf-8-sig")
    voulues = set(config.CLASSES_RESTAURANT + config.CLASSES_UNIVERSITE + config.CLASSES_POLE_ACTIVITE)
    absentes = sorted(voulues - set(tout["categorie_osm"]))
    if absentes:
        log.warning("Classes demandées mais absentes du fichier : %s (voir %s)", absentes, config.OSM_FCLASS_COUNTS.name)

    # Doublons point / polygone
    xy = np.zeros((len(tout), 2))
    for ville, g in tout.groupby("ville"):
        lat0 = config.CENTRES_VILLES[ville][0]
        xy[tout.index.get_indexer(g.index)] = logique.projeter_local(g["latitude"], g["longitude"], lat0)
    # le projeté de villes différentes n'est pas comparable, mais deux objets de villes
    # différentes sont à des dizaines de km : aucun faux doublon possible.
    noms = tout["nom"].map(logique.normaliser_nom).values
    garder = logique.dedoublonner_polygones(xy[:, 0], xy[:, 1], noms, (tout["source_geom"] == "polygone").values)
    log.info("Doublons point/polygone retirés : %d", int((~garder).sum()))
    tout = tout[garder].copy()

    # Établissements de restauration
    resto = tout[tout["categorie_osm"].isin(config.CLASSES_RESTAURANT)].copy()
    # Un même objet peut être à la fois café et boulangerie.
    cle = ["source_geom", "osm_id"]
    multiples = resto.duplicated(cle, keep=False)
    if multiples.any():
        groupes = resto.loc[multiples].groupby(cle)
        if groupes[["nom", "latitude", "longitude"]].nunique(dropna=False).gt(1).any().any():
            raise ValueError("Identifiant OSM avec plusieurs noms ou positions")
        resto.loc[multiples, "categorie_osm"] = groupes["categorie_osm"].transform(
            lambda valeurs: ";".join(sorted(set(valeurs))))
        resto = resto.drop_duplicates(cle)
    resto = resto[["osm_id", "nom", "ville", "categorie_osm", "latitude", "longitude", "source_geom", "source", "date_collecte"]]
    resto.to_csv(config.OSM_RESTAURANTS, index=False, encoding="utf-8-sig")

    # Points d'intérêt (universités et pôles d'activité)
    pois = tout[tout["categorie_osm"].isin(config.CLASSES_UNIVERSITE + config.CLASSES_POLE_ACTIVITE)].copy()
    pois["type_poi"] = np.where(pois["categorie_osm"].isin(config.CLASSES_UNIVERSITE), "universite", "pole_activite")
    pois = pois[["osm_id", "nom", "ville", "type_poi", "categorie_osm", "latitude", "longitude", "source_geom", "source", "date_collecte"]]
    pois.to_csv(config.OSM_POIS, index=False, encoding="utf-8-sig")

    config.OSM_METADATA.write_text(json.dumps({
        "source": "OpenStreetMap via Geofabrik (shapefile)", "licence": "ODbL 1.0 - © les contributeurs d'OpenStreetMap",
        "fichiers": [f.name for f in (points, polys) if f.exists()], "date_extraction": datetime.now().isoformat(timespec="seconds"),
        "date_fichier_source": datetime.fromtimestamp(points.stat().st_mtime).isoformat(timespec="seconds"),
        "zones": config.ZONES, "classes_restaurant": config.CLASSES_RESTAURANT,
        "classes_universite": config.CLASSES_UNIVERSITE, "classes_pole_activite": config.CLASSES_POLE_ACTIVITE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("=" * 60)
    log.info("Restaurants OSM : %d (noms manquants : %d)", len(resto), int(resto["nom"].isna().sum()))
    log.info("Par ville :\n%s", resto["ville"].value_counts().to_string())
    log.info("Par catégorie :\n%s", resto["categorie_osm"].value_counts().to_string())
    log.info("POI : %d\n%s", len(pois), pois.groupby(["ville", "type_poi"]).size().to_string())
    log.info("Extraction OSM terminée (%s).", config.OSM_METADATA.name)


if __name__ == "__main__":
    main()
