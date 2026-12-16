"""
Phase 2 - Extraction des données OpenStreetMap (Geofabrik Maroc)
Lit le shapefile gis_osm_pois_free_1.shp extrait de D:\\dowland\\morocco-260621-free.shp.zip
et extrait les établissements de restauration et POI (universités, commerces/bureaux)
dans les 6 principales villes marocaines.
"""

import os
import geopandas as gpd
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

SHP_PATH = "data/raw/osm_maroc/gis_osm_pois_free_1.shp"

ZONES = {
    "Casablanca": (33.48, -7.75, 33.66, -7.45),
    "Rabat":      (33.90, -6.92, 34.08, -6.75),
    "Marrakech":  (31.55, -8.10, 31.70, -7.90),
    "Tanger":     (35.70, -5.92, 35.82, -5.73),
    "Agadir":     (30.36, -9.65, 30.48, -9.50),
    "Fes":        (33.97, -5.08, 34.09, -4.93),
}


def assign_city(lat: float, lon: float):
    for ville, (lat_min, lon_min, lat_max, lon_max) in ZONES.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return ville
    return None


def main():
    print(f"📂 Chargement de {SHP_PATH}...")
    gdf = gpd.read_file(SHP_PATH)
    gdf["longitude"] = gdf.geometry.x
    gdf["latitude"] = gdf.geometry.y
    gdf["ville"] = [assign_city(lat, lon) for lat, lon in zip(gdf["latitude"], gdf["longitude"])]

    gdf_cities = gdf[gdf["ville"].notna()].copy()

    # 1. Restaurants, fast-foods, cafés, boulangeries
    restaus = gdf_cities[gdf_cities["fclass"].isin(["restaurant", "fast_food", "cafe", "bakery"])].copy()
    restaus_df = restaus[["osm_id", "name", "ville", "fclass", "latitude", "longitude"]].rename(
        columns={"name": "nom", "fclass": "categorie_osm"}
    )
    restaus_df["nom"] = restaus_df["nom"].fillna("Établissement sans nom")
    restaus_df.to_csv("data/raw/osm_restaurants.csv", index=False, encoding="utf-8-sig")

    # 2. POI (universités, collèges, banques/bureaux, hôtels, centres commerciaux)
    pois = gdf_cities[gdf_cities["fclass"].isin(["university", "college", "bank", "mall", "hotel"])].copy()
    pois["type_poi"] = pois["fclass"].apply(
        lambda x: "university" if x in ["university", "college"] else "office"
    )
    pois_df = pois[["name", "ville", "type_poi", "fclass", "latitude", "longitude"]].rename(
        columns={"name": "nom"}
    )
    pois_df.to_csv("data/raw/pois_osm.csv", index=False, encoding="utf-8-sig")

    print(f"✅ Restaurants OSM extraits : {len(restaus_df)}")
    print(restaus_df["ville"].value_counts())
    print(f"✅ POI extraits : {len(pois_df)}")


if __name__ == "__main__":
    main()
