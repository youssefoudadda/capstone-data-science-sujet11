"""Appariement Glovo avec OSM puis Overture Maps Places et calcul des variables spatiales."""
import json

import numpy as np
import pandas as pd

import config
import logique
import outils

# Correspondance explicite taxonomie Overture -> cuisine_principale (jamais déduite du nom)
OVERTURE_TAXO_VERS_CUISINE = {
    "moroccan_restaurant": "Marocain traditionnel",
    "pizza_restaurant": "Pizza",
    "burger_restaurant": "Burgers",
    "italian_restaurant": "Italien",
    "french_restaurant": "International",
    "seafood_restaurant": "Fruits de mer",
    "sushi_restaurant": "Japonais & Sushi",
    "japanese_restaurant": "Japonais & Sushi",
    "asian_restaurant": "Asiatique",
    "chinese_restaurant": "Asiatique",
    "thai_restaurant": "Asiatique",
    "indian_restaurant": "Indien",
    "lebanese_restaurant": "Libanais",
    "middle_eastern_restaurant": "Libanais",
    "shawarma_restaurant": "Chawarma",
    "sandwich_shop": "Sandwichs",
    "taco_restaurant": "Tacos",
    "mexican_restaurant": "Tacos",
    "fried_chicken_restaurant": "Poulet",
    "chicken_wings_restaurant": "Poulet",
    "fast_food_restaurant": "Snacks",
    "bakery": "Boulangerie & Pâtisserie",
    "patisserie": "Boulangerie & Pâtisserie",
    "pastry_shop": "Boulangerie & Pâtisserie",
    "cake_shop": "Sucré & Pâtisserie",
    "dessert_shop": "Sucré & Pâtisserie",
    "ice_cream_shop": "Glaces & Desserts",
    "coffee_shop": "Café & Thé",
    "tea_room": "Café & Thé",
    "cafe": "Café & Thé",
}


def charger_positions_page(log):
    """Positions trouvées sur les pages Glovo, sans les coordonnées génériques."""
    if not config.GLOVO_LOCALISATIONS.exists():
        log.info("Pas de fichier de localisations Glovo : appariement OSM / Overture uniquement.")
        return pd.DataFrame(columns=["url_glovo", "lat_page", "lon_page"])
    loc = pd.read_csv(config.GLOVO_LOCALISATIONS)
    generiques = logique.detecter_coordonnees_generiques(loc)
    if generiques:
        log.warning("Coordonnées génériques ignorées : %s", generiques)
        arrondi = loc[["lat", "lon"]].round(4).apply(tuple, axis=1)
        loc = loc[~arrondi.isin(generiques)]
    loc = loc.dropna(subset=["lat", "lon"])
    loc = loc[[logique.coords_valides_maroc(a, b) for a, b in zip(loc["lat"], loc["lon"])]]
    return loc.rename(columns={"lat": "lat_page", "lon": "lon_page"})[["url_glovo", "lat_page", "lon_page"]]


def main():
    log = outils.creer_logger("04_match_and_features")
    for f in (config.GLOVO_RAW, config.OSM_RESTAURANTS, config.OSM_POIS):
        if not f.exists():
            log.error("Fichier manquant : %s (lancez les étapes précédentes)", f)
            return
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    glovo = pd.read_csv(config.GLOVO_RAW)
    glovo = glovo[glovo["ville"].isin(config.VILLES_PROJET)].dropna(subset=["nom"]).copy()
    osm = pd.read_csv(config.OSM_RESTAURANTS)
    osm = osm[osm["ville"].isin(config.VILLES_PROJET)].reset_index(drop=True)
    pois = pd.read_csv(config.OSM_POIS)
    osm["osm_id"] = osm["source_geom"] + ":" + osm["osm_id"].astype(str)

    overture = pd.DataFrame()
    if config.OVERTURE_RESTAURANTS.exists():
        overture = pd.read_csv(config.OVERTURE_RESTAURANTS)
        overture = overture[overture["ville"].isin(config.VILLES_PROJET)].reset_index(drop=True)
        log.info("Glovo : %d | OSM : %d | Overture : %d établissements", len(glovo), len(osm), len(overture))
    else:
        log.info("Glovo : %d restaurants | OSM : %d établissements (pas de fichier Overture)", len(glovo), len(osm))

    # ------------------------------------------------------------------ 1. Appariement primaire OSM
    glovo = glovo.merge(charger_positions_page(log), on="url_glovo", how="left")
    ecartes = pd.DataFrame()
    if "conflit_fiche" in glovo:
        ecartes = glovo.loc[glovo["conflit_fiche"]].copy()
        glovo = glovo.loc[~glovo["conflit_fiche"]].copy().reset_index(drop=True)

    log.info("Appariement strict Glovo <-> OSM (seuil=%d, marge=%d)...", config.SEUIL_MATCH, config.MARGE_AMBIGUITE)
    glovo = logique.apparier_glovo_osm(glovo, osm, config.SEUIL_MATCH, config.MARGE_AMBIGUITE)

    # ------------------------------------------------------------------ 2. Appariement secondaire Overture Maps
    glovo["overture_id_match"] = pd.Series(None, index=glovo.index, dtype="object")
    glovo["nom_overture_match"] = pd.Series(None, index=glovo.index, dtype="object")
    glovo["overture_taxonomy"] = pd.Series(None, index=glovo.index, dtype="object")
    glovo["score_match_overture"] = np.nan
    for _c in ("nom_osm_match", "categorie_osm_match", "cuisine_principale"):
        if _c in glovo.columns:
            glovo[_c] = glovo[_c].astype("object")

    if len(overture):
        masque_reste = (glovo["lat_page"].isna()) & (glovo["statut_match"] != "apparie")
        reste = glovo.loc[masque_reste, ["nom", "ville"]].copy().reset_index()
        idx_orig = reste["index"].values
        ov_compat = overture.rename(columns={"overture_id": "osm_id"}).copy()
        ov_compat["osm_id"] = "ov:" + ov_compat["osm_id"].astype(str)
        ov_taxo_map = dict(zip(ov_compat["osm_id"], ov_compat["overture_taxonomy"]))

        log.info("Appariement strict complémentaire Glovo <-> Overture (%d candidats non appariés)...", len(reste))
        app_ov = logique.apparier_glovo_osm(reste.drop(columns=["index"]), ov_compat,
                                            config.SEUIL_MATCH, config.MARGE_AMBIGUITE)
        nb_ov_ok = 0
        for pos, row_ov in app_ov.iterrows():
            if row_ov["statut_match"] == "apparie":
                i = int(idx_orig[pos])
                ov_id = row_ov["osm_id_match"]
                taxo = ov_taxo_map.get(ov_id)
                glovo.loc[i, "overture_id_match"] = ov_id
                glovo.loc[i, "nom_overture_match"] = row_ov["nom_osm_match"]
                glovo.loc[i, "overture_taxonomy"] = taxo
                glovo.loc[i, "score_match_overture"] = row_ov["score_match"]
                glovo.loc[i, "statut_match"] = "apparie_overture"
                glovo.loc[i, "nom_osm_match"] = row_ov["nom_osm_match"]
                glovo.loc[i, "score_match"] = row_ov["score_match"]
                glovo.loc[i, "lat_osm"] = row_ov["lat_osm"]
                glovo.loc[i, "lon_osm"] = row_ov["lon_osm"]
                glovo.loc[i, "categorie_osm_match"] = row_ov["categorie_osm_match"]
                if pd.isna(glovo.loc[i, "cuisine_principale"]) and taxo in OVERTURE_TAXO_VERS_CUISINE:
                    glovo.loc[i, "cuisine_principale"] = OVERTURE_TAXO_VERS_CUISINE[taxo]
                nb_ov_ok += 1
        log.info("Appariements complémentaires Overture candidats : %d", nb_ov_ok)

    if len(ecartes):
        ecartes["statut_match"] = "conflit_fiche"
        glovo = pd.concat([glovo, ecartes], ignore_index=True)

    lat, lon, source, osm_self = [], [], [], []
    for _, r in glovo.iterrows():
        if pd.notna(r["lat_page"]):
            lat.append(r["lat_page"]); lon.append(r["lon_page"]); source.append("page_glovo")
            proche = (r["statut_match"] == "apparie" and
                      logique.haversine_km(r["lat_page"], r["lon_page"], r["lat_osm"], r["lon_osm"]) <= 0.15)
            osm_self.append(r["osm_id_match"] if proche else np.nan)
        elif r["statut_match"] == "apparie":
            lat.append(r["lat_osm"]); lon.append(r["lon_osm"]); source.append("appariement_osm")
            osm_self.append(r["osm_id_match"])
        elif r["statut_match"] == "apparie_overture":
            lat.append(r["lat_osm"]); lon.append(r["lon_osm"]); source.append("appariement_overture")
            osm_self.append(np.nan)
        else:
            lat.append(np.nan); lon.append(np.nan); source.append(None); osm_self.append(np.nan)
    glovo["latitude"], glovo["longitude"] = lat, lon
    glovo["source_position"], glovo["osm_id_self"] = source, osm_self

    sans_pos = glovo[glovo["latitude"].isna()]
    sans_pos[["nom", "ville", "url_glovo", "note_pct", "statut_match", "score_match"]].to_csv(
        config.DATA_PROCESSED / "glovo_sans_position.csv", index=False, encoding="utf-8-sig")
    glovo[glovo["statut_match"] == "ambigu"][["nom", "ville", "nom_osm_match", "score_match", "url_glovo"]].to_csv(
        config.DATA_PROCESSED / "match_ambigus.csv", index=False, encoding="utf-8-sig")
    ap = glovo[glovo["statut_match"].isin(["apparie", "apparie_overture"])]
    ap.sample(min(50, len(ap)), random_state=42)[
        ["nom", "nom_osm_match", "ville", "source_position", "score_match", "url_glovo"]
    ].assign(verdict="").to_csv(
        config.DATA_PROCESSED / "match_a_verifier.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ 3. Variables spatiales, ville par ville
    loc = glovo.dropna(subset=["latitude"]).copy()
    osm_out, loc_out = [], []
    for ville in config.VILLES_PROJET:
        lat0, lon0 = config.CENTRES_VILLES[ville]
        o = osm[osm["ville"] == ville].reset_index(drop=True)
        g = loc[loc["ville"] == ville].copy()
        if o.empty and g.empty:
            continue
        pos_osm = {k: i for i, k in enumerate(o["osm_id"])}
        o_xy = logique.projeter_local(o["latitude"], o["longitude"], lat0)
        g_xy = logique.projeter_local(g["latitude"], g["longitude"], lat0) if len(g) else np.zeros((0, 2))
        g_self = np.array([pos_osm.get(k, -1) if pd.notna(k) else -1 for k in g["osm_id_self"]], int)

        g["densite_concurrents_500m"] = logique.compter_voisins(g_xy, o_xy, config.RAYON_CONCURRENCE_M, g_self)
        g["densite_meme_categorie_osm_500m"] = logique.densite_par_categorie(
            g_xy, g["categorie_osm_match"].values, g_self, o_xy, o["categorie_osm"].values, config.RAYON_CONCURRENCE_M)
        g_idx = np.arange(len(g))
        g["densite_meme_cuisine_glovo_500m"] = logique.densite_par_categorie(
            g_xy, g["cuisine_principale"].values, g_idx, g_xy, g["cuisine_principale"].values, config.RAYON_CONCURRENCE_M)

        o_self = np.arange(len(o))
        o["densite_concurrents_500m"] = logique.compter_voisins(o_xy, o_xy, config.RAYON_CONCURRENCE_M, o_self)
        o["densite_meme_categorie_osm_500m"] = logique.densite_par_categorie(
            o_xy, o["categorie_osm"].values, o_self, o_xy, o["categorie_osm"].values, config.RAYON_CONCURRENCE_M)

        for _, xy, df_c in ((g, g_xy, g), (o, o_xy, o)):
            for type_poi, nom_col in (("universite", "distance_universite_km"), ("pole_activite", "distance_pole_activite_km")):
                p = pois[(pois["ville"] == ville) & (pois["type_poi"] == type_poi)]
                p_xy = logique.projeter_local(p["latitude"], p["longitude"], lat0)
                df_c[nom_col] = logique.distance_min_km(xy, p_xy)
            df_c["distance_centre_km"] = logique.haversine_km(df_c["latitude"], df_c["longitude"], lat0, lon0)
        osm_out.append(o)
        loc_out.append(g)

    osm_final = pd.concat(osm_out, ignore_index=True)
    loc_final = pd.concat(loc_out, ignore_index=True)
    modele = loc_final.dropna(subset=["note_pct"]).copy()
    modele = modele.drop(columns=["texte_brut", "lat_page", "lon_page"], errors="ignore")

    modele.to_csv(config.DATA_PROCESSED / "restaurants_modelisation.csv", index=False, encoding="utf-8-sig")
    osm_final.to_csv(config.DATA_PROCESSED / "restaurants_osm_univers.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ 4. Bilan par ville
    bilan_path = config.DATA_PROCESSED / "bilan_villes.csv"
    trip_map = {}
    if bilan_path.exists():
        b_old = pd.read_csv(bilan_path)
        if "tripadvisor_resultats_annonces" in b_old.columns:
            trip_map = dict(zip(b_old["ville"], b_old["tripadvisor_resultats_annonces"]))

    lignes_bilan = []
    for ville in sorted(config.VILLES_PROJET):
        gv = glovo[glovo["ville"] == ville]
        ov_v = osm_final[osm_final["ville"] == ville]
        mv = modele[modele["ville"] == ville]
        ovt_v = overture[overture["ville"] == ville] if len(overture) else pd.DataFrame()
        lignes_bilan.append({
            "ville": ville,
            "url_glovo": int(len(gv)),
            "notes_glovo": int(gv["note_pct"].notna().sum()),
            "conflits": int((gv["statut_match"] == "conflit_fiche").sum()),
            "osm_toutes_categories": int(len(ov_v)),
            "osm_restaurant": int((ov_v["categorie_osm"] == "restaurant").sum()),
            "overture_etablissements": int(len(ovt_v)),
            "notes_avec_position_candidate": int(len(mv)),
            "tripadvisor_resultats_annonces": trip_map.get(ville, np.nan),
        })
    pd.DataFrame(lignes_bilan).to_csv(bilan_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ 5. Rapport chiffré
    avec_note = glovo.dropna(subset=["note_pct"])
    rapport_existant = {}
    chemin_rapport = config.DATA_PROCESSED / "rapport_collecte.json"
    if chemin_rapport.exists():
        rapport_existant = json.loads(chemin_rapport.read_text(encoding="utf-8"))

    mae_desc = float((avec_note["note_pct"] - avec_note["note_pct"].mean()).abs().mean()) if len(avec_note) else np.nan
    rapport = {
        "avis_individuels_collectes": 0,
        "unite_glovo": "URL distincte, succursale non garantie",
        "positions_a_valider": "Appariements par nom et ville (OSM et Overture), à confirmer manuellement",
        "glovo_restaurants": int(len(glovo)),
        "glovo_avec_note": int(len(avec_note)),
        "statuts_appariement_tous": glovo["statut_match"].value_counts().to_dict(),
        "statuts_appariement_avec_note": avec_note["statut_match"].value_counts().to_dict(),
        "positions_par_source_avec_note": avec_note["source_position"].fillna("aucune").value_counts().to_dict(),
        "jeu_modelisation": int(len(modele)),
        "jeu_modelisation_par_ville": modele["ville"].value_counts().to_dict(),
        "osm_univers": int(len(osm_final)),
        "overture_univers": int(len(overture)),
        "taux_localisation_des_notes_pct": round(100 * len(modele) / max(len(avec_note), 1), 1),
        "villes_glovo": int(glovo["ville"].nunique()),
        "osm_par_categorie": osm_final["categorie_osm"].value_counts().to_dict(),
        "mae_moyenne_descriptive_pct": round(mae_desc, 3) if np.isfinite(mae_desc) else None,
    }
    for cle in ("observations_glovo", "urls_notees_au_moins_une_fois",
                "tripadvisor_fiches_echantillon", "tripadvisor_villes_reperes",
                "tripadvisor_correspondances_a_verifier"):
        if cle in rapport_existant:
            rapport[cle] = rapport_existant[cle]
    chemin_rapport.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("=" * 60)
    for k, v in rapport.items():
        log.info("%s : %s", k, v)
    log.info("Préparation spatiale terminée (%d fiches modélisation).", len(modele))


if __name__ == "__main__":
    main()
