"""Extraction des établissements de restauration au Maroc depuis Overture Maps Places (GeoParquet S3)."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.fs as pafs

import config
import outils

EXCLUS_BOISSONS = {
    "bar", "pub", "nightclub", "liquor_store", "brewery", "winery", "cocktail_bar",
    "wine_bar", "beer_bar", "beer_garden", "dive_bar", "sports_bar", "karaoke_bar",
    "hookah_bar", "lounge", "distillery", "cidery", "taproom",
}

TAXO_VERS_CATEGORIE = {
    "cafe": "cafe",
    "coffee_shop": "cafe",
    "tea_room": "cafe",
    "internet_cafe": "cafe",
    "cat_cafe": "cafe",
    "bakery": "bakery",
    "patisserie": "bakery",
    "pastry_shop": "bakery",
    "cake_shop": "bakery",
    "bagel_shop": "bakery",
    "donut_shop": "bakery",
    "dessert_shop": "bakery",
    "ice_cream_shop": "bakery",
    "chocolatier": "bakery",
    "fast_food_restaurant": "fast_food",
    "burger_restaurant": "fast_food",
    "pizza_restaurant": "fast_food",
    "sandwich_shop": "fast_food",
    "taco_restaurant": "fast_food",
    "kebab_shop": "fast_food",
    "shawarma_restaurant": "fast_food",
    "hot_dog_restaurant": "fast_food",
    "fried_chicken_restaurant": "fast_food",
    "chicken_wings_restaurant": "fast_food",
    "falafel_restaurant": "fast_food",
    "food_truck": "fast_food",
    "food_stand": "fast_food",
    "diner": "restaurant",
}


def assigner_ville(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    ville = np.full(len(lat), None, dtype=object)
    for nom, (la0, lo0, la1, lo1) in config.ZONES.items():
        m = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1) & (ville == None)  # noqa: E711
        ville[m] = nom
    return ville


def mapper_categorie(taxo: str) -> str:
    if not isinstance(taxo, str) or not taxo:
        return "restaurant"
    if taxo in TAXO_VERS_CATEGORIE:
        return TAXO_VERS_CATEGORIE[taxo]
    if "cafe" in taxo or "coffee" in taxo:
        return "cafe"
    if "bakery" in taxo or "pastry" in taxo or "dessert" in taxo or "ice_cream" in taxo:
        return "bakery"
    if "fast_food" in taxo or "sandwich" in taxo or "burger" in taxo or "pizza" in taxo or "taco" in taxo:
        return "fast_food"
    return "restaurant"


def main():
    log = outils.creer_logger("03b_extract_overture")
    la = [z[0] for z in config.ZONES.values()] + [z[2] for z in config.ZONES.values()]
    lo = [z[1] for z in config.ZONES.values()] + [z[3] for z in config.ZONES.values()]

    log.info("Interrogation Overture Maps release %s (S3 anonyme us-west-2)...", config.OVERTURE_RELEASE)
    fs = pafs.S3FileSystem(anonymous=True, region="us-west-2")
    s3_path = f"overturemaps-us-west-2/release/{config.OVERTURE_RELEASE}/theme=places/type=place"
    ds = pads.dataset(s3_path, filesystem=fs, format="parquet")

    filt = (
        (pc.field("bbox", "xmin") >= min(lo)) &
        (pc.field("bbox", "xmax") <= max(lo)) &
        (pc.field("bbox", "ymin") >= min(la)) &
        (pc.field("bbox", "ymax") <= max(la))
    )
    tbl = ds.to_table(
        columns=["id", "names", "taxonomy", "bbox", "confidence", "operating_status"],
        filter=filt,
    )
    log.info("Lieux bruts dans la boîte englobante des 31 villes : %d", tbl.num_rows)

    df = tbl.to_pandas()
    # Filtrage alimentation/restauration hors bars/fermés/faible confiance
    def _est_food(t):
        return isinstance(t, dict) and t.get("hierarchy") is not None and any(
            h in ("eat_and_drink", "food_and_drink") for h in t["hierarchy"]
        )

    df = df[df["taxonomy"].apply(_est_food)].copy()
    df["overture_taxonomy"] = df["taxonomy"].apply(lambda t: t.get("primary") if isinstance(t, dict) else None)
    df = df[~df["overture_taxonomy"].isin(EXCLUS_BOISSONS)].copy()
    df = df[df["operating_status"].fillna("open") != "closed"].copy()
    df = df[pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0) >= 0.5].copy()

    df["nom"] = df["names"].apply(lambda n: n.get("primary") if isinstance(n, dict) else None)
    df = df.dropna(subset=["nom"]).copy()
    df["longitude"] = df["bbox"].apply(lambda b: 0.5 * (b["xmin"] + b["xmax"]))
    df["latitude"] = df["bbox"].apply(lambda b: 0.5 * (b["ymin"] + b["ymax"]))
    df["ville"] = assigner_ville(df["latitude"].values, df["longitude"].values)
    df = df[df["ville"].isin(config.VILLES_PROJET)].copy()

    df["categorie_osm"] = df["overture_taxonomy"].map(mapper_categorie)
    df["overture_id"] = df["id"].astype(str)
    df["source"] = f"Overture Maps ({config.OVERTURE_RELEASE})"
    df["date_collecte"] = datetime.now().date().isoformat()
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").round(3)
    df["latitude"] = df["latitude"].round(6)
    df["longitude"] = df["longitude"].round(6)

    out_cols = [
        "overture_id", "nom", "ville", "categorie_osm", "overture_taxonomy",
        "confidence", "latitude", "longitude", "source", "date_collecte",
    ]
    out = df[out_cols].drop_duplicates(subset=["overture_id"]).reset_index(drop=True)
    config.OVERTURE_RESTAURANTS.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.OVERTURE_RESTAURANTS, index=False, encoding="utf-8-sig")

    meta = {
        "source": "Overture Maps Foundation — Places",
        "release": config.OVERTURE_RELEASE,
        "s3_path": f"s3://{s3_path}",
        "licence": "CDLA-Permissive-2.0 / Overture Maps (sources mixtes Open Data)",
        "date_extraction": datetime.now().isoformat(timespec="seconds"),
        "seuil_confiance": 0.5,
        "nb_etablissements": int(len(out)),
        "par_categorie": out["categorie_osm"].value_counts().to_dict(),
        "par_ville": out["ville"].value_counts().to_dict(),
    }
    config.OVERTURE_METADATA.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("Overture sauvegardé : %s (%d établissements, %.2f Mo)",
             config.OVERTURE_RESTAURANTS.name, len(out), config.OVERTURE_RESTAURANTS.stat().st_size / (1024 * 1024))
    log.info("Par catégorie : %s", meta["par_categorie"])
    log.info("Top 10 villes : %s", dict(list(meta["par_ville"].items())[:10]))


if __name__ == "__main__":
    main()
