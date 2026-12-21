"""Page 5 : Simulateur de note Glovo (%) avant ouverture."""
import numpy as np
import streamlit as st

import recommandation_sig as sig
import utils

st.caption("Estimation expérimentale de `note_pct` à partir des variables spatiales réelles calculées pour un emplacement.")

_, osm, pois, modele, _ = utils.charger_donnees_collecte()
_, eda, mod, _ = utils.charger_resumes_json()
pipeline = utils.charger_modele()

villes_dispo = sorted(modele["ville"].unique())
idx_casa = villes_dispo.index("Casablanca") if "Casablanca" in villes_dispo else 0
cats_osm = sorted(osm["categorie_osm"].unique())
idx_resto = cats_osm.index("restaurant") if "restaurant" in cats_osm else 0
cuisines_glovo = ["Non renseignée"] + sorted(modele["cuisine_principale"].dropna().unique())

col_v, col_c = st.columns(2)
ville_sim = col_v.selectbox("Ville du projet", villes_dispo, index=idx_casa, key="sim_ville")
cat_in = col_c.selectbox("Catégorie OSM envisagée", cats_osm, index=idx_resto, key="sim_cat")

cat_grille = "restaurant" if "restaurant" in cat_in else cat_in
grille = utils.calculer_grille_cachee(ville_sim, cat_grille, 0.30, 0.20, 0.20, 0.15, 0.15)

options_pos = ["Saisie manuelle des coordonnées"]
if not grille.empty:
    for _, r in grille.head(5).iterrows():
        options_pos.append(
            f"Emplacement recommandé #{int(r['rang_implantation'])} ({r['latitude']:.4f}, {r['longitude']:.4f})"
        )

with st.form("form_simulation", border=True):
    choix_pos = st.selectbox("Emplacement à évaluer", options_pos, key=f"sim_pos_choice_{ville_sim}_{cat_grille}")
    c1, c2 = st.columns(2)
    default_lat = float(grille.iloc[0]["latitude"]) if not grille.empty else float(osm[osm["ville"] == ville_sim]["latitude"].mean())
    default_lon = float(grille.iloc[0]["longitude"]) if not grille.empty else float(osm[osm["ville"] == ville_sim]["longitude"].mean())
    lat_in = c1.number_input("Latitude (WGS84)", min_value=27.0, max_value=36.5, value=default_lat, format="%.5f", key=f"sim_lat_{ville_sim}")
    lon_in = c2.number_input("Longitude (WGS84)", min_value=-13.5, max_value=-0.9, value=default_lon, format="%.5f", key=f"sim_lon_{ville_sim}")

    cuis_in = st.selectbox("Cuisine Glovo (optionnelle)", cuisines_glovo, index=0, key="sim_cuis")

    soumis = st.form_submit_button("Estimer la note Glovo (%)", type="primary", icon=":material/psychology:", width="stretch")

if soumis:
    if choix_pos != "Saisie manuelle des coordonnées" and not grille.empty:
        rang = int(choix_pos.split("#")[1].split(" ")[0])
        ligne = grille[grille["rang_implantation"] == rang].iloc[0]
        lat_eval, lon_eval = float(ligne["latitude"]), float(ligne["longitude"])
    else:
        lat_eval, lon_eval = float(lat_in), float(lon_in)

    cuis_val = None if cuis_in == "Non renseignée" else cuis_in
    X_point = sig.calculer_features_point(lat_eval, lon_eval, ville_sim, cat_in, cuis_val, osm, pois)
    pred = float(np.clip(pipeline.predict(X_point)[0], 0.0, 100.0))

    notes_ville = modele[modele["ville"] == ville_sim]["note_pct"]
    med_ville = float(notes_ville.median()) if len(notes_ville) else eda["distribution_note_pct"]["jeu_modelisation"]["mediane"]

    r1, r2, r3 = st.columns(3)
    r1.metric("Note Glovo estimée", f"{pred:.1f} %", border=True, height="stretch")
    r2.metric(f"Médiane observée ({ville_sim})", f"{med_ville:.1f} %", border=True, height="stretch")
    r3.metric("Erreur absolue moyenne (CV5)", f"{mod['mae_meilleur_cv5']:.2f} pts", border=True, height="stretch")

    with st.container(border=True):
        st.subheader("Variables spatiales mesurées au point évalué")
        st.dataframe(
            X_point,
            hide_index=True,
            alt="Variables spatiales pré-ouverture calculées pour le point simulé",
        )

    r2_best = next((r["R2_CV5"] for r in mod["comparaison"] if r["Modele"] == mod["meilleur_modele"]), 0.0)
    st.warning(
        "À interpréter avec prudence : le modèle utilise uniquement des variables de localisation et de catégorie "
        f"(R² CV5 = {r2_best:.4f}). "
        "La MAE décrit les erreurs moyennes sur 700 fiches. Une prédiction individuelle peut être beaucoup plus éloignée de la note réelle.",
        title="Limites de la simulation",
        icon=":material/warning:",
    )
