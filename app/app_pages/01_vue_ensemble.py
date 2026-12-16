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
    help=f"Correspondances OSM retenues sur {eda['effectifs']['villes_modelisation']} villes ({rapport['taux_localisation_des_notes_pct']} % des notes).",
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
        st.markdown(
            "- **1. Compréhension métier** : note de cadrage, double objectif (prédiction `note_pct` et recommandation SIG).\n"
            "- **2. Collecte** : Glovo (3 491 URL), OpenStreetMap Geofabrik (9 107 objets + 4 285 POI), TripAdvisor bloqué en HTTP 403 (6 repères publics conservés).\n"
            "- **3. Exploration (EDA)** : médiane `note_pct` à 93 %, biais de sélection et corrélations spatiales modérées.\n"
            "- **4. Préparation** : variables strictement pré-ouverture dans un `Pipeline` scikit-learn sans fuite.\n"
            "- **5. Modélisation & SHAP** : 4 modèles ML + 2 baselines naïves évalués en CV 5-fold et `GroupKFold` par ville.\n"
            "- **6. Déploiement** : cette application multipage Streamlit."
        )

with col_d:
    with st.container(border=True, height="stretch"):
        st.subheader("Limites documentées à retenir")
        st.info(
            "Les 5 826 observations Glovo et les 9 107 objets OSM décrivent deux univers distincts. "
            "L'absence d'avis individuels (TripAdvisor HTTP 403), l'absence de raster WorldPop, "
            "la dépendance à l'adresse de livraison et le taux de localisation de 9,1 % limitent "
            "la portée prédictive avant ouverture.",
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
