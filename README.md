# Offre de restauration et choix d’implantation • Sujet 11

**École Hassania des Travaux Publics (EHTP) · 2ème Année GIS · Module Data Science**  
**Binôme :** Youssef Oudadda & Hiba Farchi · **Encadrant :** Pr. Abdelhamid FADIL  
**Dépôt :** https://github.com/youssefoudadda/capstone-data-science-sujet11.git  
**Application en ligne (Streamlit) :** https://youssefoudadda-capstone-data-science-su-appstreamlit-app-jexcrt.streamlit.app/

---

## Vue d’ensemble (démarche CRISP-DM)

1. **Compréhension métier** : [note_de_cadrage.md](rapport/note_de_cadrage.md) — prédiction de la satisfaction client (`note_pct`) avant ouverture et recommandation SIG sur 31 villes marocaines.
2. **Collecte des données (`src/collecte/`)** :
   - **Glovo Maroc** : 5 826 observations brutes consolidées en **3 491 URL distinctes**, dont **2 727 notes `note_pct` cohérentes** (aucun avis individuel exposé).
   - **OpenStreetMap (Geofabrik)** : **9 107 établissements** (points + polygones, 81 doublons retirés) et **4 285 POI** (universités/collèges et pôles d’activité), sous licence **ODbL 1.0**.
   - **TripAdvisor** : bloqué en HTTP 403 (protection anti-bot, aucun contournement effectué).
   - **Jeu géolocalisé noté (`restaurants_modelisation.csv`)** : **249 établissements** appariés sur **24 villes** (seuil ≥ 95/100, marge ≥ 5), zéro donnée inventée.
3. **Exploration (`src/analyse/01_eda.py`)** : 6 figures dans `rapport/figures/` et `models/eda_summary.json` (médiane `note_pct` = 93 %, effet plafond, corrélations de Spearman spatiales modestes).
4. **Préparation & Modélisation (`src/analyse/02_modelisation.py`)** :
   - Variables strictement pré-ouverture encapsulées dans un `Pipeline` `scikit-learn` sans fuite de données (`32` colonnes après encodage).
   - 4 modèles ML en perte L1/robuste (`Huber (L1/L2)`, `Random Forest (L1)`, `XGBoost (L1)`, `LightGBM (L1)`) comparés à 2 baselines naïves (`DummyRegressor` Médiane et Moyenne) en `KFold(5)` et `GroupKFold(ville)`.
   - Meilleur modèle ML généralisable (`R² > 0`) : **Random Forest (L1)** (`MAE CV5 = 4,341` pts, `RMSE = 7,354`, `R² = +0,0364`, `GroupKFold MAE = 4,353`), surpassant le **Naïf Médiane** (`MAE CV5 = 4,365` pts, `GroupKFold = 4,438`, soit `+0,55 %` en CV5 et `+1,92 %` en spatial). Interprétation **SHAP** (`09_shap_importance.png`, `10_shap_beeswarm.png`).
5. **Moteur SIG & Application Web (`src/analyse/recommandation_sig.py`, `app/streamlit_app.py`)** :
   - Application multipage **RestauMap Maroc** (Streamlit + PyDeck + Apache ECharts) en 5 pages : Vue d’ensemble, Carte de l’offre SIG, Recommandation d’implantation (grille 500 m + zones de chalandise), Modélisation & SHAP, Simulateur pré-ouverture.
6. **Livrables finaux** : [RAPPORT_FINAL_SUJET11.pdf](rapport/RAPPORT_FINAL_SUJET11.pdf) ([version Markdown](rapport/RAPPORT_FINAL_SUJET11.md)), [PRESENTATION_SOUTENANCE_SUJET11.pptx](rapport/PRESENTATION_SOUTENANCE_SUJET11.pptx), [PRESENTATION_SOUTENANCE_SUJET11.tex](rapport/PRESENTATION_SOUTENANCE_SUJET11.tex) et [01_EDA_Modelisation.ipynb](notebooks/01_EDA_Modelisation.ipynb).

---

## Arborescence du projet

```text
Mon_projet/
├── .streamlit/config.toml            # Thème visuel sobre de l'application Streamlit
├── app/
│   ├── streamlit_app.py              # Point d'entrée multipage (st.navigation)
│   ├── utils.py                      # Chargement mis en cache (@st.cache_data / resource)
│   └── app_pages/                    # 01_vue_ensemble .. 05_simulateur
├── data/
│   ├── raw/                          # Données brutes consolidées (osm_maroc/ ignoré par Git)
│   └── processed/                    # Jeu modélisation (249), univers OSM (9 107), bilans
├── models/                           # best_pipeline.joblib, model_comparison.csv, résumés JSON
├── notebooks/01_EDA_Modelisation.ipynb
├── rapport/
│   ├── RAPPORT_FINAL_SUJET11.pdf     # Rapport académique final (PDF)
│   ├── RAPPORT_FINAL_SUJET11.md      # Version source Markdown
│   ├── PRESENTATION_SOUTENANCE_SUJET11.pptx
│   ├── PRESENTATION_SOUTENANCE_SUJET11.tex
│   ├── note_de_cadrage.md
│   ├── dictionnaire_collecte.md
│   └── figures/                      # Graphiques EDA/CV/SHAP et captures de l'app
├── src/
│   ├── collecte/                     # Scripts d'extraction et préparation SIG
│   └── analyse/                      # 01_eda.py, 02_modelisation.py, recommandation_sig.py
├── tests/                            # test_analyse_et_app.py (vérification modèle, SIG et app)
├── JOURNAL.md
└── requirements.txt
```

---

## Installation et exécution (PowerShell)

```powershell
# 1. Créer l'environnement virtuel et installer les dépendances
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. (Optionnel) Reproduire la préparation SIG et l'extraction OSM
#    Prérequis : shapefiles Geofabrik dans data/raw/osm_maroc/
.\venv\Scripts\python.exe src/collecte/03_extract_osm.py
.\venv\Scripts\python.exe src/collecte/04_match_and_features.py

# 3. Reproduire l'EDA, la modélisation ML et les figures SHAP
.\venv\Scripts\python.exe src/analyse/01_eda.py
.\venv\Scripts\python.exe src/analyse/02_modelisation.py

# 4. Vérifier le pipeline ML, le moteur SIG et les 5 pages Streamlit
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# 5. Lancer l'application web Streamlit en local
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### Déploiement en ligne (Streamlit Community Cloud)
- **URL de l’application déployée :** [RestauMap Maroc — Streamlit Community Cloud](https://youssefoudadda-capstone-data-science-su-appstreamlit-app-jexcrt.streamlit.app/)
- **Fichier principal (Main file path) :** `app/streamlit_app.py` (dépôt `youssefoudadda/capstone-data-science-sujet11`, branche `main`).

---

## Sources, licences et limites

- **OpenStreetMap (Geofabrik Maroc)** : Données © les contributeurs d’OpenStreetMap, [licence ODbL 1.0](https://www.openstreetmap.org/copyright).
- **Glovo** : pages publiques consultées en mode invité sans donnée personnelle ([conditions](https://glovoapp.com/docs/fr/legal/terms/)).
- **WorldPop** : raster 100 m Maroc non inclus (`05_add_population.py` prêt dès ajout du `.tif`).
- **TripAdvisor** : bloqué en HTTP 403 ; aucun avis individuel collecté.

Voir [JOURNAL.md](JOURNAL.md), [dictionnaire_collecte.md](rapport/dictionnaire_collecte.md) et [RAPPORT_FINAL_SUJET11.md](rapport/RAPPORT_FINAL_SUJET11.md).
