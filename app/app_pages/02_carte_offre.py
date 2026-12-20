"""Page 2 : Carte interactive multi-couches de l'offre de restauration et des POI."""
import pandas as pd
import pydeck as pdk
import streamlit as st

import utils

st.caption("Superposition des établissements OpenStreetMap, des fiches Glovo localisées et des pôles de demande.")

_, osm, pois, modele, _ = utils.charger_donnees_collecte()

villes_dispo = sorted(osm["ville"].unique())
idx_casa = villes_dispo.index("Casablanca") if "Casablanca" in villes_dispo else 0
cats_dispo = sorted(osm["categorie_osm"].unique())

with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 2.0, 1.0], vertical_alignment="bottom")
    ville_sel = c1.selectbox("Ville étudiée", villes_dispo, index=idx_casa, key="carte_ville")
    cats_sel = c2.pills(
        "Catégories OSM affichées",
        cats_dispo,
        default=cats_dispo,
        selection_mode="multi",
        key="carte_cats",
    )
    afficher_pois = c3.toggle("Afficher les POI (universités & pôles)", value=True, key="carte_pois")

if not cats_sel:
    cats_sel = cats_dispo

osm_v = osm[(osm["ville"] == ville_sel) & (osm["categorie_osm"].isin(cats_sel))].copy()
mod_v = modele[modele["ville"] == ville_sel].copy()
pois_v = pois[pois["ville"] == ville_sel].copy()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Établissements OSM filtrés", f"{len(osm_v):,}".replace(",", " "), border=True, height="stretch")
k2.metric("Fiches Glovo localisées", f"{len(mod_v)}", border=True, height="stretch")
k3.metric("Universités / collèges OSM", f"{int((pois_v['type_poi'] == 'universite').sum())}", border=True, height="stretch")
k4.metric("Pôles d'activité OSM", f"{int((pois_v['type_poi'] == 'pole_activite').sum())}", border=True, height="stretch")

if len(osm_v):
    lat_c = float(osm_v["latitude"].mean())
    lon_c = float(osm_v["longitude"].mean())
else:
    lat_c, lon_c = 33.59, -7.615

osm_v["nom_aff"] = osm_v["nom"].fillna("Sans nom OSM")
osm_v["label_couche"] = "OSM : " + osm_v["categorie_osm"].astype(str)
osm_v["detail"] = "Densité 500 m : " + osm_v["densite_concurrents_500m"].astype(str)

couches = [
    pdk.Layer(
        "ScatterplotLayer",
        data=osm_v[["latitude", "longitude", "nom_aff", "label_couche", "detail"]],
        get_position=["longitude", "latitude"],
        get_fill_color=[100, 116, 139, 130],
        get_radius=35,
        radius_min_pixels=3,
        radius_max_pixels=9,
        pickable=True,
    )
]

if len(mod_v):
    mod_v["nom_aff"] = mod_v["nom"]
    mod_v["label_couche"] = "Glovo (" + mod_v["source_position"].fillna("localisé").astype(str) + " · " + mod_v["note_pct"].astype(int).astype(str) + " %)"
    mod_v["detail"] = "Concurrents 500 m : " + mod_v["densite_concurrents_500m"].astype(str) + " | Pop. 500 m : " + mod_v["population_500m"].fillna(0).astype(int).astype(str)
    # Dégradé rouge -> vert selon note_pct
    norm = ((mod_v["note_pct"] - 70.0) / 30.0).clip(0.0, 1.0)
    mod_v["r"] = (220 * (1.0 - norm) + 15 * norm).astype(int)
    mod_v["g"] = (38 * (1.0 - norm) + 157 * norm).astype(int)
    mod_v["b"] = (38 * (1.0 - norm) + 88 * norm).astype(int)
    couches.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=mod_v[["latitude", "longitude", "nom_aff", "label_couche", "detail", "r", "g", "b"]],
            get_position=["longitude", "latitude"],
            get_fill_color=["r", "g", "b", 230],
            get_line_color=[17, 24, 39, 255],
            stroked=True,
            line_width_min_pixels=1,
            get_radius=65,
            radius_min_pixels=5,
            radius_max_pixels=13,
            pickable=True,
        )
    )

if afficher_pois and len(pois_v):
    pois_v["nom_aff"] = pois_v["nom"].fillna("POI sans nom")
    pois_v["label_couche"] = "POI : " + pois_v["type_poi"].astype(str)
    pois_v["detail"] = "Classe : " + pois_v["categorie_osm"].astype(str)
    pois_v["r"] = pois_v["type_poi"].map({"universite": 29, "pole_activite": 217}).fillna(100).astype(int)
    pois_v["g"] = pois_v["type_poi"].map({"universite": 78, "pole_activite": 119}).fillna(100).astype(int)
    pois_v["b"] = pois_v["type_poi"].map({"universite": 216, "pole_activite": 6}).fillna(100).astype(int)
    couches.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=pois_v[["latitude", "longitude", "nom_aff", "label_couche", "detail", "r", "g", "b"]],
            get_position=["longitude", "latitude"],
            get_fill_color=["r", "g", "b", 200],
            get_radius=80,
            radius_min_pixels=4,
            radius_max_pixels=12,
            pickable=True,
        )
    )

with st.container(border=True):
    st.pydeck_chart(
        pdk.Deck(
            layers=couches,
            initial_view_state=pdk.ViewState(latitude=lat_c, longitude=lon_c, zoom=12, pitch=0),
            tooltip={"text": "{nom_aff}\n{label_couche}\n{detail}"},
        ),
        height=500,
        alt=f"Carte géospatiale de l'offre de restauration et des POI à {ville_sel}",
    )
    st.caption(
        "Légende : gris = établissements OSM · vert/rouge = fiches Glovo localisées selon note_pct · "
        "bleu = universités · orange = pôles d'activité."
    )

if len(osm_v):
    cat_df = osm_v["categorie_osm"].value_counts().reset_index()
    cat_df.columns = ["categorie", "effectif"]
    with st.container(border=True):
        st.subheader(f"Répartition par catégorie OSM à {ville_sel}")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": cat_df},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [{"type": "bar", "encode": {"x": "effectif", "y": "categorie"}}],
            },
            height=max(200, 60 + 36 * len(cat_df)),
            alt=f"Répartition des établissements OSM par catégorie à {ville_sel}",
        )
