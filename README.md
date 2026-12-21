# Offre de restauration et choix d’implantation • Sujet 11

**École Hassania des Travaux Publics (EHTP) · 2ème Année GIS · Module Data Science**  
**Binôme :** Youssef Oudadda & Hiba Farchi · **Encadrant :** Pr. Abdelhamid FADIL  
**Dépôt :** https://github.com/youssefoudadda/capstone-data-science-sujet11.git  
**Application en ligne (Streamlit) :** https://youssefoudadda-capstone-data-science-su-appstreamlit-app-jexcrt.streamlit.app/

---

## Ce que permettent les données

Sur 2 727 fiches notées, 700 ont une position candidate dans 30 des 31 villes. La [revue de 50 paires](rapport/revue_appariements.csv) relève 40 concordances nominales sans réserve et 10 cas à vérifier. Elle ne mesure pas la précision des adresses. Les noms et villes proviennent des données déjà publiées dans ce dépôt.

Le modèle Huber réduit la MAE de 0,099 point en validation classique et de 0,041 point sur des villes tenues à l’écart. Les [intervalles par bootstrap](models/incertitude.json) incluent zéro. Le R² spatial de −0,0462 indique que la somme des erreurs quadratiques dépasse celle d’une constante égale à la moyenne globale observée. La concentration des notes et les rares erreurs importantes limitent l’intérêt prédictif. SHAP décrit XGBoost uniquement.

Le classement SIG sert à choisir des zones à visiter. Il conserve la première zone dans 255 des [310 scénarios](models/sensibilite_sig.csv). Les poids expriment des priorités métier. L’annexe du rapport détaille les hypothèses, les limites de l’audit et les calculs. On peut lancer l’application avec les données consolidées, sans télécharger les fichiers géographiques originaux.

## Vue d’ensemble (démarche CRISP-DM)

1. **Compréhension métier** : prédiction de la satisfaction client (`note_pct`) avant ouverture et recommandation SIG sur 31 villes marocaines (cadrage détaillé dans [RAPPORT_FINAL_SUJET11.pdf](rapport/RAPPORT_FINAL_SUJET11.pdf)).
2. **Collecte des données (`src/collecte/`)** :
   - **Glovo Maroc** : 5 826 observations brutes consolidées en **3 491 URL distinctes**, dont **2 727 notes `note_pct` cohérentes** (aucun avis individuel exposé).
   - **OpenStreetMap (Geofabrik)** : **9 107 établissements** (points + polygones, 81 doublons retirés) et **4 285 POI** (universités/collèges et pôles d’activité), sous licence **ODbL 1.0**.
   - **Overture Maps Places (`2026-12-16.0`)** : **11 167 établissements** de restauration au Maroc (`CDLA-Permissive-2.0`), utilisés en appariement secondaire strict (`≥ 95/100`, marge `≥ 5`).
   - **WorldPop 100 m Maroc 2025 (`R2025A`, CC BY 4.0)** : population résidentielle réelle dans 500 m et 1 000 m (**0 NaN**).
   - **TripAdvisor** : bloqué en HTTP 403 (protection anti-bot, aucun contournement effectué).
   - **Jeu géolocalisé noté (`restaurants_modelisation.csv`)** : **700 fiches** appariées sur **30 villes** (**249** OSM + **451** Overture Maps, soit **25,7 %** des notes Glovo ; `cuisine_principale` renseignée à **54,0 %**), zéro donnée inventée.
3. **Exploration (`src/analyse/01_eda.py`)** : analyse exploratoire complète (`models/eda_summary.json`, médiane `note_pct` = 93 %, effet plafond ; `population_500m` est la variable la plus corrélée : Spearman ρ = `+0,1674`, p < 0,0001) et notebook [01_EDA_Modelisation.ipynb](notebooks/01_EDA_Modelisation.ipynb).
4. **Préparation & Modélisation (`src/analyse/02_modelisation.py`)** :
   - 14 variables strictement pré-ouverture (dont `population_500m`, `log_population_500m`, `concurrents_par_1000hab`) encapsulées dans un `Pipeline` `scikit-learn` sans fuite de données (`56` colonnes après encodage).
   - 4 modèles ML en perte L1/robuste (`Huber (L1/L2)`, `Random Forest (L1)`, `XGBoost (L1)`, `LightGBM (L1)`) comparés à 2 baselines naïves (`DummyRegressor` Médiane et Moyenne) en `KFold(5)` et `GroupKFold(ville)`.
   - Meilleur modèle ML (`MAE CV5`) : **Huber (L1/L2)** (`MAE CV5 = 4,483` pts, `GroupKFold = 4,591`), surpassant le **Naïf Médiane** (`MAE CV5 = 4,583` pts, `GroupKFold = 4,631`, soit **`+2,17 %`** en CV5). Les 4 modèles battent la médiane en CV5 (`XGBoost (L1)` : `4,530`, `RMSE = 7,264`). Interprétation **SHAP** sur `XGBoost (L1)` (`09_shap_importance.png`, `10_shap_beeswarm.png`) : `Population WorldPop (500 m)` n° 1 (`0,3678`).
5. **Moteur SIG & Application Web (`src/analyse/recommandation_sig.py`, `app/streamlit_app.py`)** :
   - Application multipage **RestauMap Maroc** (Streamlit + PyDeck + Apache ECharts) en 5 pages : Vue d’ensemble, Carte de l’offre SIG, Recommandation d’implantation (grille 500 m + **population WorldPop** + zones de chalandise), Modélisation & SHAP, Simulateur pré-ouverture.
6. **Livrables finaux** : [RAPPORT_FINAL_SUJET11.pdf](rapport/RAPPORT_FINAL_SUJET11.pdf), [PRESENTATION_SOUTENANCE_SUJET11.pptx](rapport/PRESENTATION_SOUTENANCE_SUJET11.pptx) et [01_EDA_Modelisation.ipynb](notebooks/01_EDA_Modelisation.ipynb).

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
│   ├── raw/                          # Données brutes consolidées (osm_maroc/ et worldpop/ ignorés par Git)
│   └── processed/                    # Jeu modélisation (700), univers OSM (9 107 + pop.), bilans
├── models/                           # best_pipeline.joblib, model_comparison.csv, résumés JSON
├── notebooks/01_EDA_Modelisation.ipynb
├── rapport/
│   ├── RAPPORT_FINAL_SUJET11.pdf     # Rapport académique final (cadrage + 6 phases CRISP-DM)
│   ├── PRESENTATION_SOUTENANCE_SUJET11.pptx # Support de soutenance (15 min)
│   └── figures/                      # Figures prédictions & SHAP utilisées par l'app
├── src/
│   ├── collecte/                     # Scripts d'extraction et préparation SIG
│   └── analyse/                      # 01_eda.py, 02_modelisation.py, recommandation_sig.py
├── tests/                            # test_analyse_et_app.py (vérification modèle, SIG et app)
└── requirements.txt
```

---

## Installation et exécution (PowerShell)

```powershell
# 1. Créer l'environnement virtuel et installer les dépendances
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Pour le notebook, installer aussi Jupyter et IPython.
# 2. (Optionnel) Reproduire l'extraction Overture/OSM, l'appariement et la population WorldPop
#    Prérequis : shapefiles Geofabrik dans data/raw/osm_maroc/ et raster WorldPop dans data/raw/worldpop/
.\venv\Scripts\python.exe src/collecte/03_extract_osm.py
.\venv\Scripts\python.exe src/collecte/03b_extract_overture.py
.\venv\Scripts\python.exe src/collecte/04_match_and_features.py
.\venv\Scripts\python.exe src/collecte/05_add_population.py

# 3. Reproduire l'EDA, la modélisation ML et les figures SHAP
.\venv\Scripts\python.exe src/analyse/01_eda.py
.\venv\Scripts\python.exe src/analyse/02_modelisation.py
.\venv\Scripts\python.exe src/analyse/03_validation.py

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
- **Overture Maps Foundation (Places `2026-12-16.0`)** : [overturemaps.org](https://overturemaps.org/), Open Data (`CDLA-Permissive-2.0`).
- **WorldPop 100 m Maroc 2025 (`R2025A`, constrained)** : [data.worldpop.org](https://data.worldpop.org/), licence **CC BY 4.0** (raster ignoré par Git, valeurs agrégées dans `data/processed/`).
- **Glovo** : pages publiques consultées en mode invité sans donnée personnelle ([conditions](https://glovoapp.com/docs/fr/legal/terms/)).
- **TripAdvisor** : bloqué en HTTP 403 ; aucun avis individuel collecté.

Voir [RAPPORT_FINAL_SUJET11.pdf](rapport/RAPPORT_FINAL_SUJET11.pdf) et la [présentation de soutenance](rapport/PRESENTATION_SOUTENANCE_SUJET11.pptx).
