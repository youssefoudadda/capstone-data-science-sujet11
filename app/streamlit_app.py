r"""
Point d'entrée principal de l'application web RestauMap Maroc (Capstone Sujet 11).
EHTP · 2ème Année GIS · Binôme : Youssef Oudadda & Hiba Farchi.

Lancement :
  .\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

st.set_page_config(layout="wide")

pages = [
    st.Page(
        "app_pages/01_vue_ensemble.py",
        title="Vue d'ensemble · RestauMap Maroc",
        icon=":material/dashboard:",
        help="Chiffres clés vérifiés de la collecte (31 villes), démarche CRISP-DM et couverture par ville.",
    ),
    st.Page(
        "app_pages/02_carte_offre.py",
        title="Carte de l'offre · SIG",
        icon=":material/map:",
        help="Exploration cartographique de l'univers OSM (9 107 objets), des fiches Glovo localisées (OSM + Overture Maps) et des POI.",
    ),
    st.Page(
        "app_pages/03_implantation.py",
        title="Recommandation d'implantation",
        icon=":material/location_on:",
        help="Analyse multicritères par grille de 500 m, zones de chalandise et concurrence directe.",
    ),
    st.Page(
        "app_pages/04_modelisation.py",
        title="Modélisation & SHAP",
        icon=":material/analytics:",
        help="Comparaison des 4 modèles ML et 2 baselines naïves (CV 5-fold et GroupKFold ville) et valeurs SHAP.",
    ),
    st.Page(
        "app_pages/05_simulateur.py",
        title="Simulateur de note",
        icon=":material/psychology:",
        help="Estimation de note Glovo (%) avant ouverture à partir de la localisation réelle et de la catégorie.",
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.divider()
    st.caption("EHTP · 2e année GIS · Sujet 11")
    st.caption("Youssef Oudadda & Hiba Farchi")
    st.caption("Encadrant : Pr. A. Fadil")

st.title(page.title, icon=page.icon, anchor=False)
page.run()
