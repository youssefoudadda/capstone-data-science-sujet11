"""Utilitaires partagés et chargement mis en cache pour l'application Streamlit."""
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
ANALYSE_DIR = RACINE / "src" / "analyse"
COLLECTE_DIR = RACINE / "src" / "collecte"
for p in (str(ANALYSE_DIR), str(COLLECTE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import recommandation_sig as sig  # noqa: E402

DATA_RAW = RACINE / "data" / "raw"
DATA_PROCESSED = RACINE / "data" / "processed"
MODELS_DIR = RACINE / "models"
FIGURES_DIR = RACINE / "rapport" / "figures"


@st.cache_data(ttl="30m")
def charger_donnees_collecte():
    """Charge les jeux vérifiés en lecture seule."""
    glovo = pd.read_csv(DATA_RAW / "glovo_raw.csv")
    osm = pd.read_csv(DATA_PROCESSED / "restaurants_osm_univers.csv")
    pois = pd.read_csv(DATA_RAW / "pois_osm.csv")
    modele = pd.read_csv(DATA_PROCESSED / "restaurants_modelisation.csv")
    bilan = pd.read_csv(DATA_PROCESSED / "bilan_villes.csv")
    return glovo, osm, pois, modele, bilan


@st.cache_data(ttl="30m")
def charger_resumes_json():
    """Charge les résumés JSON vérifiés (collecte, EDA, modélisation)."""
    rapport_collecte = json.loads((DATA_PROCESSED / "rapport_collecte.json").read_text(encoding="utf-8"))
    eda_summary = json.loads((MODELS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    modeling_summary = json.loads((MODELS_DIR / "modeling_summary.json").read_text(encoding="utf-8"))
    model_comp = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    return rapport_collecte, eda_summary, modeling_summary, model_comp


@st.cache_resource
def charger_modele():
    """Charge le pipeline scikit-learn sérialisé (avec ré-entraînement de secours si incompatibilité Cloud)."""
    chemin = MODELS_DIR / "best_pipeline.joblib"
    try:
        return joblib.load(chemin)
    except Exception:
        spec = importlib.util.spec_from_file_location("mod_02", ANALYSE_DIR / "02_modelisation.py")
        mod_02 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod_02)
        df = pd.read_csv(DATA_PROCESSED / "restaurants_modelisation.csv")
        X = mod_02.construire_features_pre_ouverture(df)
        y = pd.to_numeric(df["note_pct"], errors="coerce")
        summary = json.loads((MODELS_DIR / "modeling_summary.json").read_text(encoding="utf-8"))
        nom_modele = summary.get("meilleur_modele", "XGBoost (L1)")
        modeles = mod_02.definir_modeles()
        pipe = modeles.get(nom_modele, next(iter(modeles.values())))
        pipe.fit(X, y)
        return pipe


@st.cache_data(ttl="30m")
def calculer_grille_cachee(ville: str, categorie_cible: str, w_conc: float,
                           w_pop: float, w_pole: float, w_univ: float, w_vit: float) -> pd.DataFrame:
    """Calcule et met en cache la grille d'opportunité SIG pour une ville."""
    _, osm, pois, _, _ = charger_donnees_collecte()
    poids = {
        "concurrence_directe": w_conc,
        "demande_population": w_pop,
        "poles_activite": w_pole,
        "universites": w_univ,
        "vitalite_urbaine": w_vit,
    }
    return sig.calculer_grille_opportunite(osm, pois, ville, categorie_cible=categorie_cible, pas_m=500.0, poids=poids)
