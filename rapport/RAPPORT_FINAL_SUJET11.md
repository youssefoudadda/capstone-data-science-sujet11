# Rapport Final — Capstone Project Data Science (Sujet 11)
## Offre de restauration et choix d'implantation au Maroc

**Établissement :** École Hassania des Travaux Publics (EHTP) — 2ème Année Génie de l'Information Spatiale (GIS)  
**Module :** Data Science  
**Encadrant :** Pr. Abdelhamid FADIL  
**Binôme :** Youssef Oudadda & Hiba Farchi  
**Date :** Décembre 2026  

---

## 1. Note de cadrage et Compréhension du métier (Phase 1 CRISP-DM)

### 1.1 Contexte et problématique
L'ouverture d'un restaurant au Maroc repose sur un arbitrage complexe entre l'attractivité d'une zone (densité de pôles d'activité et universitaires, accessibilité au centre-ville) et la pression concurrentielle locale. Ce projet répond à une **double problématique** issue du sujet 11 :
1. **Volet prédictif (Machine Learning)** : Estimer l'indicateur de satisfaction d'un restaurant (`note_pct`, pourcentage de recommandations Glovo) à partir des seules variables disponibles **avant ouverture** (catégorie, ville, densité de concurrents dans 500 m, distances aux pôles).
2. **Volet décisionnel (SIG / GIS)** : Cartographier l'offre existante et recommander des zones d'implantation candidates avec visualisation des **zones de chalandise (500 m)** et de la **concurrence directe**.

### 1.2 Périmètre et critères de succès
- **Périmètre géographique** : 31 zones urbaines marocaines (dont Casablanca, Rabat et Marrakech avec relevés multi-secteurs ou détaillés, complétées par 28 villes de l'extension).
- **Cible retenue** : `note_pct` (entier de 0 à 100 % sur Glovo), sans conversion arbitraire vers une note sur 5.
- **Critère de succès relatif** : en raison de l'effet plafond des notes Glovo (médiane à 93 %), l'évaluation compare systématiquement chaque modèle ML à deux baselines naïves (`DummyRegressor` médiane et moyenne) en validation croisée 5-fold et spatiale (`GroupKFold` par ville).

---

## 2. Collecte des données et faisabilité (Phase 2 CRISP-DM)

Conformément au cours (*Data Collection*), la collecte s'est appuyée sur une vérification préalable de `robots.txt` et des conditions d'utilisation (`src/collecte/00_check_access.py`), un `User-Agent` académique identifié et des pauses d'au moins 1 seconde :

| Source | Protocole & accès | Volume réel vérifié | Rôle & licence |
|---|---|---|---|
| **Glovo Maroc** | `robots.txt` autorisé, pages publiques relevées en mode invité (`01_scrape_glovo.py`) | **5 826 observations** $\rightarrow$ **3 491 URL distinctes**, dont **2 727 notes `note_pct`** cohérentes (89 conflits écartés, 675 sans note) | Fournit la cible `note_pct` et les catégories Glovo (aucun avis individuel exposé) |
| **OpenStreetMap (Geofabrik)** | Archive locale (`gis_osm_pois_free_1.shp` + `gis_osm_pois_a_free_1.shp`, 81 doublons point/polygone retirés) via `03_extract_osm.py` | **9 107 établissements** (`cafe` : 4 704 ; `restaurant` : 3 121 ; `fast_food` : 850 ; `bakery` : 427 ; `bakery;cafe` : 5) + **4 285 POI** (universités/collèges et pôles d'activité) | Base spatiale SIG (concurrence 500 m et distances), licence **ODbL 1.0** |
| **TripAdvisor** | **HTTP 403** (protection anti-bot dès les 2 premières requêtes sur Casablanca/Rabat) | **0 fiche scrapée** ; 6 compteurs publics (5 289 résultats annoncés) et 6 fiches de référence relevés séparément | Source exclue de la collecte massive ; aucun contournement effectué |
| **WorldPop** | Raster 100 m Maroc absent de `data/raw/worldpop/` | **0 valeur inventée** | L'étape `05_add_population.py` reste prête à exécuter dès ajout du `.tif` |

**Principe de rigueur appliqué** : aucune valeur manquante ou position géographique n'est imputée artificiellement (aucune coordonnée aléatoire ni population constante par ville), les bandeaux promotionnels (`-40% sur produits choisis`) sont filtrés, et les deux univers (Glovo et OSM) sont conservés distincts sans jamais être additionnés.

---

## 3. Compréhension des données — EDA (Phase 3 CRISP-DM)

L'exploration (`src/analyse/01_eda.py`) met en évidence plusieurs résultats clés :
1. **Effet plafond et biais de sélection** ([01_distribution_note_pct.png](figures/01_distribution_note_pct.png)) :
   - Sur les **2 727** fiches Glovo notées : moyenne = **91,02 %**, médiane = **93,0 %**, écart-type = **8,10**, quartiles = **89 % / 96 %** (min 21 %, max 100 %).
   - Sur les **249** fiches géolocalisées appariées à OSM : moyenne = **91,71 %**, médiane = **93,0 %**, écart-type = **7,51**, quartiles = **90 % / 96 %** (min 49 %, max 100 %).
2. **Couverture et rôle des polygones OSM** ([02_couverture_villes_glovo_osm.png](figures/02_couverture_villes_glovo_osm.png), [03_categories_osm_et_geometrie.png](figures/03_categories_osm_et_geometrie.png)) : l'ajout de la couche surfacique `gis_osm_pois_a_free_1.shp` a porté l'univers OSM de 8 793 à **9 107** objets et réduit de 14 à **5** le nombre de villes sans POI universitaire.
3. **Corrélations linéaires/monotones faibles avant ouverture** ([04_variables_spatiales_vs_note.png](figures/04_variables_spatiales_vs_note.png), [05_matrice_correlation.png](figures/05_matrice_correlation.png)) :
   - `distance_centre_km` vs `note_pct` : $\rho = +0{,}1311$ ($p = 0{,}0387$, $n = 249$)
   - `distance_universite_km` vs `note_pct` : $\rho = -0{,}0786$ ($p = 0{,}2242$, $n = 241$)
   - `densite_concurrents_500m` vs `note_pct` : $\rho = +0{,}0375$ ($p = 0{,}5558$, $n = 249$)
   - `distance_pole_activite_km` vs `note_pct` : $\rho = +0{,}0187$ ($p = 0{,}7685$, $n = 249$)

---

## 4. Préparation des données et appariement SIG (Phase 4 CRISP-DM)

1. **Appariement strict Glovo $\leftrightarrow$ OSM (`04_match_and_features.py`)** : normalisation des noms, exclusion des mots génériques et des chaînes ambiguës (seuil de similarité $\ge 95/100$ et marge $\ge 5$ points sur le second candidat, unicité garantie par `osm_id`). Cela produit **249 fiches notées et localisées** sur **24 villes** (taux de localisation = **9,1 %**). Les **2 478** fiches notées sans position certaine sont exclues de la modélisation spatiale plutôt que d'être géolocalisées arbitrairement.
2. **Projection et variables spatiales** : calcul en projection plane métrique locale (`logique.projeter_local`, projection équirectangulaire tangente en mètres ; les centroïdes des polygones OSM étant calculés en UTM 29N `EPSG:32629` dans `03_extract_osm.py`) et recherche `cKDTree` sans auto-comptage (`osm_id_self` exclu). Les 8 valeurs manquantes de `distance_universite_km` (villes sans POI université dans OSM) sont conservées en `NaN` dans le CSV et imputées **uniquement à l'intérieur des plis d'entraînement** via `SimpleImputer(strategy="median", add_indicator=True)`.
3. **Variables pré-ouverture et complétude (`src/analyse/02_modelisation.py`)** : 8 variables numériques (`densite_concurrents_500m`, `densite_meme_categorie_osm_500m`, `distance_universite_km`, `distance_pole_activite_km`, `distance_centre_km`, `ratio_meme_categorie_500m`, `log_densite_concurrents`, `proximite_centre_inv`) + 3 variables catégorielles (`categorie_osm_match` renseignée à 100 %, `ville` à 100 %, `cuisine_principale` renseignée à 30,5 % soit 76/249 fiches — les 69,5 % manquants étant imputés en `"Non renseignée"` sans inférence sur le nom). Toutes les variables post-ouverture (`nombre_avis_min`, `rang`, `secteurs_observes`, `score_match`) sont strictement exclues.

---

## 5. Modélisation, Validation Croisée et Interprétation SHAP (Phase 5 CRISP-DM)

Quatre familles de modèles en **perte L1 / robuste** (adaptée à l'asymétrie forte de `note_pct` et à la métrique MAE) ont été comparées aux deux baselines naïves avec un double protocole de validation croisée (**5-fold aléatoire** et **`GroupKFold` groupé par ville**) :

| Modèle | MAE CV5 (± écart-type) | RMSE CV5 | $R^2$ CV5 | MAE GroupKFold (ville) | $R^2$ GroupKFold |
|---|---:|---:|---:|---:|---:|
| **Huber (L1/L2)** | **4,328** (± 0,841) | 7,655 | -0,0440 | 4,468 | -0,0744 |
| **Random Forest (L1)** *(retenu)* | **4,341** (± 0,850) | **7,354** | **+0,0364** | **4,353** | **+0,0044** |
| **XGBoost (L1)** | 4,345 (± 0,901) | 7,465 | +0,0073 | 4,404 | -0,0185 |
| **LightGBM (L1)** | 4,349 (± 0,876) | 7,528 | -0,0097 | 4,433 | -0,0310 |
| **Naïf (Médiane)** | 4,365 (± 0,797) | 7,710 | -0,0590 | 4,438 | -0,0822 |
| **Naïf (Moyenne)** | 4,626 (± 0,656) | 7,530 | -0,0100 | 4,731 | -0,0313 |

### Interprétation des résultats et SHAP
- **Constat honnête et choix du modèle** ([07_comparaison_modeles.png](figures/07_comparaison_modeles.png), [08_predictions_vs_reel.png](figures/08_predictions_vs_reel.png)) : grâce à l'optimisation L1/robuste, **les 4 modèles ML surpassent la médiane naïve en MAE CV5** (`4,328` à `4,349` vs `4,365`). Bien que `Huber (L1/L2)` ait une MAE CV5 légèrement plus basse (`4,328`), son $R^2$ reste négatif (`-0,0440`) et il échoue en généralisation par ville (`4,468 > 4,438`). Nous retenons donc **`Random Forest (L1)`**, seul modèle à battre `Naïf (Médiane)` **sur les 6 métriques simultanément** (MAE CV5 = **4,341**, gain **+0,55 %** ; RMSE = **7,354** ; $R^2 = +0{,}0364$ ; `GroupKFold` MAE = **4,353**, gain **+1,92 %**, $R^2 = +0{,}0044$).
- **Explication métier (SHAP)** ([09_shap_importance.png](figures/09_shap_importance.png), [10_shap_beeswarm.png](figures/10_shap_beeswarm.png)) : les 5 variables les plus influentes sur `Random Forest (L1)` sont le **ratio de concurrence de même catégorie dans 500 m** (`1,0955`), la **proximité du centre** (`0,4270`), la **distance au centre-ville** (`0,3631`), la **distance à l'université** (`0,1973`) et la **densité de même catégorie OSM** (`0,1537`). Le gain prédictif restant modéré (`+0,55 %` en CV5), la localisation pré-ouverture ne suffit pas à remplacer la qualité culinaire et le prix : la valeur opérationnelle majeure du projet réside dans le moteur SIG d'implantation.

---

## 6. Moteur SIG et Application Web Déployée (Phase 6 CRISP-DM)

L'application multipage **RestauMap Maroc** (`app/streamlit_app.py`, Streamlit + PyDeck + Apache ECharts) — accessible en ligne sur [Streamlit Community Cloud](https://youssefoudadda-capstone-data-science-su-appstreamlit-app-jexcrt.streamlit.app/) — intègre 5 vues :
1. **Vue d'ensemble** : KPIs vérifiés et graphique comparatif par ville (sans additionner Glovo et OSM).
2. **Carte de l'offre · SIG** : superposition interactive des 9 107 établissements OSM, des 249 fiches Glovo localisées (colorées selon `note_pct`) et des 4 285 POI.
3. **Recommandation d'implantation (`src/analyse/recommandation_sig.py`)** : évaluation multicritères sur une grille régulière de 500 m restreinte au tissu urbain actif, pondération ajustable (concurrence directe, proximité pôles, proximité universités, vitalité urbaine modérée) avec renormalisation automatique si une ville n'a pas de POI universitaire, et affichage PyDeck des **zones de chalandise (polygones de 500 m)** du Top 5 face aux concurrents directs.
4. **Modélisation & SHAP** : tableau des métriques CV5 / GroupKFold, comparatif ECharts et graphiques SHAP.
5. **Simulateur de note** : formulaire pré-ouverture calculant en temps réel les variables spatiales d'un point `(lat, lon)` via `calculer_features_point()` et appelant `models/best_pipeline.joblib`, avec affichage explicite de la marge d'incertitude.

---

## 7. Qualité, Reproductibilité, Limites et Perspectives

- **Validation technique et qualité** : ensemble des tests d'intégration validés (`tests/test_analyse_et_app.py`) vérifiant l'absence de valeurs manquantes sur les coordonnées/cible, la non-régression du moteur SIG `recommandation_sig.py`, le chargement de `best_pipeline.joblib` et l'exécution sans exception des 5 pages de l'application Streamlit.
- **Limites et perspectives** :
  1. Intégrer le raster **WorldPop 100 m Maroc** (`05_add_population.py`) ou les données du recensement HCP pour disposer d'une vraie variable de demande résidentielle.
  2. Obtenir un jeu de données autorisé pour TripAdvisor / menus / gammes de prix et avis textuels (l'API commerciale `developer-tripadvisor.com` étant plafonnée à 3–5 avis récents par lieu, payante après faible quota, et interdisant par CGU le stockage local pour l'entraînement ML), et enrichir `cuisine_principale` (aujourd'hui renseignée à 30,5 %, soit 69,5 % manquants).
  3. Remplacer les fenêtres rectangulaires des villes par des limites communales officielles (GADM / HCP) et calculer les zones de chalandise par isochrones sur réseau routier (`osmnx` / Valhalla).
