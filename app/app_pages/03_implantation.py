"""Page 3 : Recommandation d'implantation multicritères et zones de chalandise (500 m)."""
import pandas as pd
import pydeck as pdk
import streamlit as st

import recommandation_sig as sig
import utils

st.caption("Grille de 500 m dans l’emprise des commerces OSM. La population est interpolée à partir des trois commerces voisins. Pour la catégorie restaurant, la zone en tête reste identique dans 255 des 310 essais de variation des poids par défaut. Vérifiez les sites sur le terrain.")

_, osm, pois, _, _ = utils.charger_donnees_collecte()
villes_dispo = sorted(osm["ville"].unique())
idx_casa = villes_dispo.index("Casablanca") if "Casablanca" in villes_dispo else 0
cats_cibles = ["restaurant", "fast_food", "cafe", "bakery"]

with st.container(border=True):
    c1, c2 = st.columns(2)
    ville_sel = c1.selectbox("Ville cible", villes_dispo, index=idx_casa, key="imp_ville")
    cat_sel = c2.selectbox("Catégorie de concurrence directe OSM", cats_cibles, index=0, key="imp_cat")

    st.markdown("**Pondération des critères d'opportunité**")
    w1, w2, w3, w4, w5 = st.columns(5)
    w_conc = w1.slider("Faible concurrence", 0.0, 1.0, 0.30, 0.05, key="w_conc")
    w_pop = w2.slider("Population (WorldPop)", 0.0, 1.0, 0.20, 0.05, key="w_pop")
    w_pole = w3.slider("Pôles d'activité", 0.0, 1.0, 0.20, 0.05, key="w_pole")
    w_univ = w4.slider("Universités", 0.0, 1.0, 0.15, 0.05, key="w_univ")
    w_vit = w5.slider("Vitalité modérée", 0.0, 1.0, 0.15, 0.05, key="w_vit")

grille = utils.calculer_grille_cachee(ville_sel, cat_sel, w_conc, w_pop, w_pole, w_univ, w_vit)

if not any((w_conc, w_pop, w_pole, w_univ, w_vit)):
    st.warning("Sélectionnez au moins un critère avec un poids positif.")
    st.stop()

if grille.empty:
    st.warning("Aucun établissement OSM disponible pour construire la grille de cette ville.", title="Grille vide")
else:
    top5 = grille.head(5).copy()
    top10 = grille.head(10).copy()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cellules urbaines évaluées", f"{len(grille)}", border=True, height="stretch")
    m2.metric("Meilleur score d'opportunité", f"{top5.iloc[0]['score_opportunite']:.1f} / 100", border=True, height="stretch")
    m3.metric("Concurrents directs (#1, 500 m)", f"{int(top5.iloc[0]['densite_directe_500m'])}", border=True, height="stretch")
    m4.metric("Distance pôle (#1)", f"{top5.iloc[0]['distance_pole_activite_km']:.2f} km", border=True, height="stretch")

    # Préparation des polygones de zones de chalandise (rayon 500 m) pour le Top 5
    polygones = []
    for _, row in top5.iterrows():
        polygones.append({
            "polygon": sig.generer_polygone_chalandise(row["latitude"], row["longitude"], rayon_m=500.0),
            "nom_aff": f"Zone recommandée #{int(row['rang_implantation'])}",
            "detail": f"Score : {row['score_opportunite']:.1f}/100 | Concurrents directs : {int(row['densite_directe_500m'])}",
        })
    poly_df = pd.DataFrame(polygones)

    osm_v = osm[osm["ville"] == ville_sel].copy()
    directs = osm_v[osm_v["categorie_osm"].astype(str).str.contains(cat_sel, regex=False)].copy()
    directs["nom_aff"] = directs["nom"].fillna("Concurrent OSM sans nom")
    directs["detail"] = "Catégorie : " + directs["categorie_osm"].astype(str)

    top5["nom_aff"] = "Emplacement #" + top5["rang_implantation"].astype(str)
    top5["detail"] = "Score : " + top5["score_opportunite"].astype(str) + "/100"

    couches = [
        pdk.Layer(
            "PolygonLayer",
            data=poly_df,
            get_polygon="polygon",
            get_fill_color=[15, 118, 110, 60],
            get_line_color=[15, 118, 110, 230],
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=directs[["latitude", "longitude", "nom_aff", "detail"]],
            get_position=["longitude", "latitude"],
            get_fill_color=[220, 38, 38, 150],
            get_radius=35,
            radius_min_pixels=3,
            radius_max_pixels=8,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=top5[["latitude", "longitude", "nom_aff", "detail"]],
            get_position=["longitude", "latitude"],
            get_fill_color=[15, 118, 110, 255],
            get_line_color=[255, 255, 255, 255],
            stroked=True,
            line_width_min_pixels=2,
            get_radius=95,
            radius_min_pixels=7,
            radius_max_pixels=15,
            pickable=True,
        ),
    ]

    with st.container(border=True):
        st.subheader(f"Top 5 zones de chalandise (500 m) et concurrents directs — {ville_sel}")
        st.pydeck_chart(
            pdk.Deck(
                layers=couches,
                initial_view_state=pdk.ViewState(
                    latitude=float(top5.iloc[0]["latitude"]),
                    longitude=float(top5.iloc[0]["longitude"]),
                    zoom=12,
                    pitch=0,
                ),
                tooltip={"text": "{nom_aff}\n{detail}"},
            ),
            height=500,
            alt=f"Carte des 5 zones de chalandise recommandées de 500 m et des concurrents directs ({cat_sel}) à {ville_sel}",
        )
        st.caption("Cercles verts = zones de chalandise 500 m du Top 5 · Points rouges = concurrents directs OSM.")

    with st.container(border=True):
        st.subheader("Classement des 10 meilleurs emplacements candidats")
        st.dataframe(
            top10,
            hide_index=True,
            column_config={
                "rang_implantation": st.column_config.NumberColumn("Rang", format="%d"),
                "score_opportunite": st.column_config.ProgressColumn("Score (/100)", min_value=0, max_value=100),
                "densite_directe_500m": st.column_config.NumberColumn("Concurrence directe (500 m)", format="%d"),
                "densite_totale_500m": st.column_config.NumberColumn("Établissements OSM (500 m)", format="%d"),
                "population_500m": st.column_config.NumberColumn("Pop. WorldPop (500 m)", format="%.0f"),
                "distance_universite_km": st.column_config.NumberColumn("Dist. université (km)", format="%.2f"),
                "distance_pole_activite_km": st.column_config.NumberColumn("Dist. pôle (km)", format="%.2f"),
                "distance_centre_km": st.column_config.NumberColumn("Dist. centre (km)", format="%.2f"),
            },
            alt=f"Tableau des 10 meilleurs emplacements recommandés à {ville_sel} pour la catégorie {cat_sel}",
        )

    st.info(
        "Cet indice croise les établissements OpenStreetMap (ODbL 1.0) et la population résidentielle "
        "WorldPop 100 m Maroc 2025 (CC BY 4.0, interpolée sur la grille). Il n'intègre pas encore "
        "le coût du loyer ni la qualité culinaire. Les « pôles d'activité » (banques, centres commerciaux, "
        "administrations) servent d'approximation aux zones de bureaux.",
        title="Limites de la recommandation d'implantation",
        icon=":material/info:",
    )
