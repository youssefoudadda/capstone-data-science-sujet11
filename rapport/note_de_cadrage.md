# Note de Cadrage — Capstone Project Data Science
## Sujet 11 : Offre de restauration et choix d'implantation

**Établissement :** École Hassania des Travaux Publics (EHTP) — 2ème Année GIS  
**Module :** Data Science  
**Encadrant :** Pr. Abdelhamid FADIL  
**Équipe :** Youssef Oudadda / Hiba FARCHI  
**Dépôt GitHub :** https://github.com/youssefoudadda/capstone-data-science-sujet11.git

---

## 1. Contexte et Problématique

Le secteur de la restauration dans les grandes métropoles marocaines (Casablanca, Rabat, Marrakech, etc.) connaît une forte dynamique portée par l'urbanisation, le tourisme et la généralisation des plateformes numériques. Toutefois, l'ouverture d'un nouvel établissement repose sur un arbitrage complexe entre attractivité d'une zone (proximité des pôles d'activité, des campus et du centre-ville) et pression concurrentielle locale.

Ce projet répond à une **double problématique** :
1. **Prédiction pré-ouverture (Machine Learning)** : Estimer l'indicateur de satisfaction d'un restaurant (`note_pct`, pourcentage de recommandations Glovo) à partir des seules variables disponibles **avant ouverture** (catégorie, ville, densité de concurrents dans 500 m, accessibilité aux pôles).
2. **Aide à l'implantation (SIG / GIS)** : Cartographier l'offre existante et recommander des emplacements candidats sur grille urbaine régulière (500 m), avec visualisation des zones de chalandise et de la concurrence directe.

---

## 2. Objectifs du Projet

- **Collecter automatiquement et éthiquement** des données réelles issues de sources hétérogènes : plateforme de livraison (Glovo Maroc) et base géospatiale ouverte (OpenStreetMap via Geofabrik), tout en documentant les limites d'accès rencontrées sur TripAdvisor et WorldPop (audit de faisabilité en sections 4 et 6).
- **Analyser spatialement et statistiquement** l'offre de restauration existante (répartition par ville, effet plafond de la cible, corrélations spatiales).
- **Modéliser** la satisfaction client en comparant au moins 3 familles d'algorithmes avec validation croisée (`KFold` et `GroupKFold` par ville), baselines naïves et interprétabilité (**SHAP**).
- **Déployer un Data Product** : une application web interactive Streamlit intégrant des cartes géospatiales (offre, zones de chalandise 500 m, concurrence directe) et un simulateur pré-ouverture transparent sur l'incertitude.

---

## 3. Utilisateurs Cibles et Questions Métier

**Utilisateurs cibles :** Porteurs de projets, restaurateurs indépendants, franchiseurs et investisseurs souhaitant évaluer le potentiel d'un emplacement avant l'ouverture.

**Questions métier auxquelles le projet répond :**
- *Q1 :* Quel est le pouvoir prédictif réel des variables de localisation et de catégorie disponibles avant ouverture sur `note_pct` (en l'absence de données internes de prix ou d'avis textuels) ?
- *Q2 :* La densité de concurrents (toutes catégories ou même catégorie) dans un rayon de 500 m pénalise-t-elle la note ou traduit-elle simplement la structure du tissu commercial ?
- *Q3 :* Quels secteurs urbains offrent le meilleur compromis multicritères entre faible concurrence directe, proximité des pôles d'activité/universités et vitalité commerciale modérée ?

---

## 4. Périmètre, Audit de Faisabilité et Définition des Variables

- **Périmètre géographique :** 31 villes marocaines recensées dans [le bilan par ville](../data/processed/bilan_villes.csv) (dont Casablanca, Rabat, Marrakech, Fès, Tanger et Agadir), avec **24 villes** représentées dans le jeu de modélisation géolocalisé certifié.
- **Volume indicatif de l'énoncé vs réalité collectée :**
  - *Tableau indicatif du sujet 11 :* 5 000 à 10 000 restaurants et ~50 000 avis. Conformément aux consignes générales (page 1 de l'énoncé), cette liste et ces volumes sont donnés **à titre indicatif** et adaptés selon la faisabilité technique et légale des sources.
  - *Volume réel vérifié sans données inventées :* **3 491 URL Glovo distinctes** (**2 727** notes `note_pct` cohérentes, **0 avis individuel** exposé), **9 107 établissements OSM** et **4 285 POI** sur 31 villes, produisant **249 fiches notées et géolocalisées certifiées** (seuil d'appariement $\ge 95/100$, marge $\ge 5$ pts).
- **Méthodologie :** Processus **CRISP-DM** en 6 phases.

### Variable cible (Target)
- `note_pct` : pourcentage de recommandations positives affiché sur Glovo Maroc (`0` à `100 %`), conservé dans son unité native sans conversion arbitraire sur 5.

### Variables explicatives (Suivi initial vs Statut après audit Phase 2)
| Catégorie | Variable (énoncé / cadrage initial) | Statut après audit (Phase 2) | Justification méthodologique et source |
| :--- | :--- | :--- | :--- |
| **Offre & Catégorie** | `categorie_osm_match` | **Retenue (100 %)** | Classe OSM de l'établissement apparié (`restaurant`, `cafe`, `fast_food`, `bakery`, `bakery;cafe` — 249/249). |
| **Offre & Catégorie** | `cuisine_principale` | **Retenue (30,5 %)** | Issue des catégories Glovo (renseignée sur 76/249 fiches ; les 69,5 % manquants sont conservés en `"Non renseignée"` dans le pipeline sans inférence à partir du nom). |
| **Notoriété** | `nombre_avis` (`nombre_avis_min`) | **Écartée du ML** | Variable post-ouverture : exclue volontairement de la modélisation pour éviter toute fuite de données (*data leakage*). |
| **Prix & Avis** | `gamme_prix` (€ à €€€€), ~50 000 avis textuels | **Non disponibles** | TripAdvisor bloqué en HTTP 403 dès les premières requêtes ; API officielle (`developer-tripadvisor.com` / Terra) plafonnée à 3–5 avis récents par lieu, payante au-delà d'un faible quota et interdisant par CGU le stockage en dataset local et l'entraînement ML ; Glovo n'expose pas d'avis individuels ni de gamme de prix normalisée. |
| **Services** | `livraison`, `reservation`, `wifi`, `terrasse`, `parking` | **Retirées du périmètre** | Absentes du tableau indicatif de l'énoncé et non exposées de manière exploitable sur les sources publiques retenues (aucune valeur simulée). |
| **Localisation & Concurrence (SIG)** | `ville`, `latitude`, `longitude`, `densite_concurrents_500m`, `densite_meme_categorie_osm_500m`, `ratio_meme_categorie_500m`, `log_densite_concurrents` | **Retenues (100 %)** | Calculées depuis l'univers OpenStreetMap (Geofabrik, ODbL 1.0) hors établissement lui-même. `latitude`/`longitude` servent aux cartes et au calcul SIG (hors features ML directes). |
| **Demande & Accessibilité** | `distance_centre_km`, `proximite_centre_inv`, `distance_pole_activite_km`, `distance_universite_km` | **Retenues** | Calculées depuis les centres-villes et les 4 285 POI OSM (universités/collèges et pôles d'activité). Les 8 `NaN` de `distance_universite_km` (villes sans campus cartographié) sont imputés uniquement dans les plis de validation croisée. |
| **Démographie & Découpage** | `population_quartier`, `quartier` | **En perspective** | Raster WorldPop 100 m Maroc absent en local et limites communales officielles HCP non intégrées (refus de toute population constante ou fictive ; script `05_add_population.py` prêt dès ajout du `.tif`). |

---

## 5. Critères de Succès

- **Critères Data / Modélisation :**
  - Jeu de données propre, traçable et documenté (`0` valeur inventée, aucune fuite de données dans le `Pipeline` `scikit-learn`).
  - Au moins **3 modèles** comparés en perte L1/robuste (`Huber (L1/L2)`, `Random Forest (L1)`, `XGBoost (L1)`, `LightGBM (L1)`) avec validation croisée `KFold(5)` et spatiale `GroupKFold(5)` par ville.
  - Évaluation **relative** par rapport aux baselines naïves entraînées sur les mêmes plis (`DummyRegressor` médiane et moyenne) en MAE, RMSE et $R^2$ (indispensable vu la forte concentration de `note_pct` autour de la médiane de 93 %).
  - Interprétation des prédictions via l'importance des variables et les valeurs **SHAP**.
- **Critères Applicatifs :**
  - Application web Streamlit déployable et documentée (`app/streamlit_app.py`, 5 pages).
  - Affichage cartographique des zones de chalandise recommandées (500 m) et de la densité de concurrents par catégorie.

---

## 6. Conditions de Collecte, Éthique et Limites

Lors de la consultation des [conditions d'utilisation de Glovo Maroc](https://glovoapp.com/docs/fr/legal/terms/), aucune interdiction explicite de consultation automatisée n'a été relevée pour les pages publiques en mode invité, ce qui ne vaut pas autorisation formelle de réutilisation massive. L'équipe respecte `robots.txt`, applique une temporisation d'au moins 1 seconde avec un `User-Agent` académique identifié, ne collecte aucune donnée personnelle (conformité Loi 09-08) et interrompt immédiatement toute collecte en cas de refus d'accès (HTTP 403 sur TripAdvisor). Le recours à l'API commerciale TripAdvisor (`developer-tripadvisor.com` / plateforme Terra) a également été écarté après vérification documentaire : elle limite les réponses standard à 3–5 avis récents, passe à une facturation à l'usage après un faible quota initial, et ses CGU interdisent la constitution de jeux de données locaux pour entraîner des modèles ML.
