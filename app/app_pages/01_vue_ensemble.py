"""Page 1 : Vue d'ensemble des données collectées et du cycle CRISP-DM."""
import streamlit as st

import utils

st.caption("Synthèse des données collectées sur 31 villes marocaines.")

_, _, pois, modele, bilan = utils.charger_donnees_collecte()
rapport, eda, mod, _ = utils.charger_resumes_json()

# Ligne de KPIs homogènes (tous sans delta pour conserver une hauteur égale)
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "URL Glovo distinctes",
    f"{rapport['glovo_restaurants']:,}".replace(",", " "),
    border=True,
    height="stretch",
    help="5 826 observations brutes regroupées par URL sur 31 villes.",
)
c2.metric(
    "Fiches Glovo notées",
    f"{rapport['glovo_avec_note']:,}".replace(",", " "),
    border=True,
    height="stretch",
    help="Notes cohérentes retenues (89 URL contradictoires écartées, 0 avis individuel).",
)
c3.metric(
    "Univers OSM (4 classes)",
    f"{rapport['osm_univers']:,}".replace(",", " "),
    border=True,
    height="stretch",
    help="Points + polygones Geofabrik (restaurants, fast_food, cafés, boulangeries). Ne pas additionner à Glovo.",
)
c4.metric(
    "Jeu géolocalisé noté",
    f"{rapport['jeu_modelisation']}",
    border=True,
    height="stretch",
    help=f"Correspondances OSM et Overture Maps retenues sur {eda['effectifs']['villes_modelisation']} villes ({rapport['taux_localisation_des_notes_pct']} % des notes).",
)

st.space("small")

with st.container(border=True):
    st.subheader("Couverture comparée par ville (top 12 par fiches Glovo notées)")
    top_villes = bilan.sort_values("notes_glovo", ascending=False).head(12).copy()
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": top_villes[["ville", "notes_glovo", "osm_toutes_categories", "notes_avec_position_candidate"]]},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
            "yAxis": {"type": "value"},
            "series": [
                {"type": "bar", "name": "Glovo notées", "encode": {"x": "ville", "y": "notes_glovo"}},
                {"type": "bar", "name": "Univers OSM", "encode": {"x": "ville", "y": "osm_toutes_categories"}},
                {"type": "bar", "name": "Jeu SIG noté", "encode": {"x": "ville", "y": "notes_avec_position_candidate"}},
            ],
        },
        height=380,
        alt="Comparaison par ville du nombre de fiches Glovo notées, de l'univers OSM et des fiches appariées, sans les additionner",
    )

col_g, col_d = st.columns(2)
with col_g:
    with st.container(border=True, height="stretch"):
        st.subheader("Démarche CRISP-DM réalisée")
        n_glovo = f"{rapport['glovo_restaurants']:,}".replace(",", " ")
        n_osm = f"{rapport['osm_univers']:,}".replace(",", " ")
        n_ov = f"{rapport.get('overture_univers', 0):,}".replace(",", " ")
        st.markdown(
            f"- **1. Compréhension métier** : note de cadrage, double objectif (prédiction `note_pct` et recommandation SIG).\n"
            f"- **2. Collecte** : Glovo ({n_glovo} URL), OSM Geofabrik ({n_osm} objets + 4 285 POI), Overture Maps ({n_ov} lieux), WorldPop 100 m 2025 ; TripAdvisor bloqué HTTP 403.\n"
            f"- **3. Exploration (EDA)** : médiane `note_pct` à 93 %, effet plafond, population WorldPop 2025 et corrélations spatiales.\n"
            f"- **4. Préparation** : {rapport['jeu_modelisation']} fiches avec position candidate (OSM + Overture) dans un `Pipeline` scikit-learn sans fuite.\n"
            f"- **5. Modélisation & SHAP** : 4 modèles ML en perte L1/robuste + 2 baselines naïves en CV 5-fold et `GroupKFold` par ville.\n"
            f"- **6. Déploiement** : cette application multipage Streamlit."
        )

with col_d:
    with st.container(border=True, height="stretch"):
        st.subheader("Limites documentées à retenir")
        st.info(
            f"Les données Glovo, OSM (ODbL 1.0) et Overture Maps décrivent des référentiels distincts (jamais additionnés). "
            f"WorldPop 100 m Maroc 2025 (CC BY 4.0) fournit la population résidentielle (0 NaN). "
            f"L'absence d'avis individuels et de prix (TripAdvisor HTTP 403) ainsi que le taux de localisation de "
            f"{rapport['taux_localisation_des_notes_pct']} % restent les principales limites avant ouverture.",
            title="Transparence méthodologique",
            icon=":material/info:",
        )
        st.caption(
            f"Données OpenStreetMap © les contributeurs OSM (ODbL 1.0) · "
            f"Moyenne note_pct (n={len(modele)}) : {eda['distribution_note_pct']['jeu_modelisation']['moyenne']} % · "
            f"MAE médiane naïve CV5 : {mod['mae_naif_mediane_cv5']:.2f} pts."
        )

with st.container(border=True):
    st.subheader("Tableau complet par ville (31 zones)")
    st.dataframe(
        bilan.sort_values("url_glovo", ascending=False),
        hide_index=True,
        alt="Bilan quantitatif complet des 31 villes marocaines entre Glovo, OpenStreetMap et TripAdvisor",
    )
