# Journal de bord — Projet Data Science (Sujet 11)

**Binôme :** Youssef Oudadda & Hiba Farchi (EHTP, 2e année GIS)  
**Sujet :** Offre de restauration et choix d'implantation au Maroc

---

## 1. Cadrage initial (CRISP-DM Phase 1)
- Rédaction de `rapport/note_de_cadrage.md` : définition du double objectif (prédiction de la satisfaction client `note_pct` avant ouverture et recommandation d'emplacements SIG) sur 31 villes marocaines.
- Adoption d'un critère d'évaluation relatif face à des baselines naïves (médiane et moyenne), la distribution des notes sur les plateformes de livraison étant fortement concentrée vers le haut.

## 2. Collecte multi-sources et vérifications éthiques (Phase 2)
- **Contrôle préalable (`00_check_access.py`)** : lecture de `robots.txt` et vérification des codes HTTP avec `User-Agent` académique identifié et temporisation d'au moins 1 s.
  - **OpenStreetMap (Geofabrik Maroc)** : source ouverte utilisable sous licence **ODbL 1.0** (`200 OK`).
  - **TripAdvisor** : retour **HTTP 403** (protection anti-bot) sur les pages villes ; source exclue de la collecte automatisée sans contournement.
  - **Glovo Maroc** : pages publiques consultées en mode invité ; conservation stricte du pourcentage affiché (`note_pct` brut) et filtrage des bandeaux promotionnels, sans collecte de données personnelles (conformité loi 09-08 / CNDP) ni avis individuels (non exposés).
- **Extraction OpenStreetMap (`03_extract_osm.py`)** : traitement conjoint des couches points (`gis_osm_pois_free_1.shp`) et polygones (`gis_osm_pois_a_free_1.shp`) Geofabrik après dédoublonnage point/polygone (81 doublons écartés). Résultat : **9 107 établissements** (`cafe` : 4 704 ; `restaurant` : 3 121 ; `fast_food` : 850 ; `bakery` : 427 ; `bakery;cafe` : 5) et **4 285 POI** (universités/collèges et pôles d'activité).
- **Consolidation Glovo** : **5 826 observations** ramenées à **3 491 URL distinctes**, dont **2 727 fiches avec `note_pct` cohérente** (89 conflits de fiche écartés).
- **Population WorldPop** : raster 100 m Maroc absent en local ; aucune valeur démographique fictive insérée (`05_add_population.py` laissé modulaire pour intégration ultérieure).

## 3. Préparation SIG et appariement (`04_match_and_features.py`, Phase 3 & 4)
- Rapprochement prudent Glovo ↔ OSM par nom normalisé, exclusion des chaînes ambiguës et seuil de similarité ≥ 95/100 (marge ≥ 5 pts) : **249 établissements notés et géolocalisés** sur **24 villes** (`data/processed/restaurants_modelisation.csv`, taux de localisation de 9,1 %).
- Projection plane métrique locale (`logique.projeter_local` ; centroïdes des polygones OSM calculés en UTM 29N `EPSG:32629` dans `03_extract_osm.py`) et calcul `cKDTree` sans auto-comptage : densités dans 500 m, distances aux universités, pôles d'activité et centres-villes. Les 8 valeurs manquantes de `distance_universite_km` sont laissées en `NaN`.

## 4. Exploration, Modélisation ML & Moteur SIG (Phase 3 à 6)
- **EDA (`src/analyse/01_eda.py`)** : médiane `note_pct` = **93,0 %** (globale comme appariée), corrélations de Spearman modestes avec les distances urbaines (maximum `distance_centre_km` : ρ = +0,1311, p = 0,0387). Génération des figures `01` à `06`.
- **Modélisation (`src/analyse/02_modelisation.py`)** : comparaison en perte L1/robuste (`Huber (L1/L2)`, `Random Forest (L1)`, `XGBoost (L1)` et `LightGBM (L1)`) face aux baselines `Naïf (Médiane)` et `Naïf (Moyenne)` en `KFold(5)` et `GroupKFold` par ville dans un `Pipeline` scikit-learn sans fuite pré-ouverture. **Random Forest (L1)** obtient `MAE CV5 = 4,341` pts (`RMSE = 7,354`, `R² = +0,0364`) et `GroupKFold MAE = 4,353` pts (`R² = +0,0044`), battant la médiane naïve (`4,365` en CV5, `4,438` en spatial ; `+0,55 %` en CV5) sur toutes les métriques tout en confirmant le poids dominant des facteurs internes non observés (justifiant le moteur SIG). Génération des figures `07` à `10` (dont SHAP).
- **Application Web (`app/streamlit_app.py`)** : développement de l'interface multipage **RestauMap Maroc** (5 vues : vue d'ensemble, carte SIG, recommandation sur grille 500 m via `src/analyse/recommandation_sig.py`, modélisation & SHAP, simulateur pré-ouverture), déployée sur https://youssefoudadda-capstone-data-science-su-appstreamlit-app-jexcrt.streamlit.app/.
- **Rédaction finale** : export du rapport académique [RAPPORT_FINAL_SUJET11.pdf](rapport/RAPPORT_FINAL_SUJET11.pdf) et préparation des supports de soutenance [PRESENTATION_SOUTENANCE_SUJET11.pptx](rapport/PRESENTATION_SOUTENANCE_SUJET11.pptx) et [PRESENTATION_SOUTENANCE_SUJET11.tex](rapport/PRESENTATION_SOUTENANCE_SUJET11.tex).
