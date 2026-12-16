# Note de Cadrage — Capstone Project Data Science
## Sujet 11 : Offre de restauration et choix d'implantation

**Établissement :** École Hassania des Travaux Publics (EHTP) — 2ème Année GIS  
**Module :** Data Science   
**Équipe :** Youssef Oudadda / Hiba FARCHI
**Dépôt GitHub :** https://github.com/youssefoudadda/capstone-data-science-sujet11.git

---

## 1. Contexte et Problématique

Le secteur de la restauration dans les grandes métropoles marocaines (Casablanca, Rabat, Marrakech) connaît une forte dynamique portée par l'urbanisation, le tourisme et la généralisation des plateformes numériques (livraison et avis en ligne). Toutefois, le taux d'échec des nouveaux établissements reste élevé en raison d'un mauvais choix d'emplacement, d'une méconnaissance de la concurrence locale ou d'un positionnement tarifaire inadapté au quartier.

Ce projet répond à une **double problématique** :
1. **Prédiction de performance** : Estimer la note moyenne de satisfaction d'un restaurant à partir de ses caractéristiques intrinsèques (cuisine, prix, services) et de son environnement géographique.
2. **Aide à l'implantation (SIG)** : Identifier et recommander les zones géographiques les plus prometteuses pour ouvrir un nouveau restaurant selon un type de cuisine et une gamme de prix donnés.

---

## 2. Objectifs du Projet

- **Collecter automatiquement** un jeu de données réel et hétérogène combinant des plateformes de restauration (Glovo, TripAdvisor) et des données géographiques (OpenStreetMap, recensement HCP).
- **Analyser spatialement et statistiquement** l'offre de restauration existante (répartition, saturation par type de cuisine, corrélation avec la note).
- **Modéliser** la note moyenne en comparant au moins 3 algorithmes de Machine Learning avec validation croisée et interprétabilité (SHAP).
- **Déployer un Data Product** : une application web interactive intégrant des cartes géospatiales (zones de chalandise et densité de concurrents) et un simulateur de note.

---

## 3. Utilisateurs Cibles et Questions Métier

**Utilisateurs cibles :** Porteurs de projets, restaurateurs indépendants, franchiseurs et investisseurs souhaitant évaluer la viabilité d'un emplacement avant l'ouverture.

**Questions métier auxquelles le projet répond :**
- *Q1 :* Quels facteurs influencent le plus la note d'un restaurant (gamme de prix, services, type de cuisine, accessibilité) ?
- *Q2 :* La densité de concurrents dans un rayon de 500 m pénalise-t-elle la note moyenne ou crée-t-elle un effet d'attractivité ?
- *Q3 :* Quels quartiers offrent le meilleur compromis entre forte demande potentielle (population, bureaux, universités) et faible concurrence directe ?

---

## 4. Périmètre et Définition des Variables

- **Périmètre géographique :** 31 villes marocaines recensées dans [le bilan par ville](../data/processed/bilan_villes.csv), dont Casablanca, Rabat, Marrakech, Agadir, Fès et Tanger. Trois villes disposent de relevés par secteur. Les autres sont couvertes par des listes génériques.
- **Volume cible :** 5 000 à 10 000 restaurants et ~50 000 avis collectés.
- **Méthodologie :** Processus **CRISP-DM** en 6 phases.

### Variable cible (Target)
- La cible de régression est `note_pct`, le pourcentage de recommandations Glovo. La note TripAdvisor sur cinq est étudiée séparément sur un échantillon de contrôle.

### Variables explicatives retenues (Features)
| Catégorie | Variables | Justification métier |
| :--- | :--- | :--- |
| **Offre & Positionnement** | `type_cuisine`, `gamme_prix` (€ à €€€€), `nombre_avis` | Capture la spécialité culinaire, le standing tarifaire et la notoriété. |
| **Services** | `livraison`, `reservation`, `wifi`, `terrasse`, `parking` | Mesure la qualité de service et le confort client. |
| **Localisation & Concurrence (SIG)** | `ville`, `quartier`, `latitude`, `longitude`, `densite_concurrents_500m`, `densite_meme_cuisine_500m` | Évalue la saturation globale et la concurrence directe dans un rayon de 500 m. |
| **Demande & Accessibilité** | `population_quartier`, `distance_centre_km`, `distance_universite_km`, `distance_bureaux_km` | Estime le bassin de clientèle potentielle (résidents, étudiants, actifs). |

---

## 5. Critères de Succès

- **Critères Data / Modélisation :**
  - Jeu de données propre, structuré et documenté (sans fuite de données lors de la préparation).
  - Au moins **3 modèles** comparés avec validation croisée 5-fold.
  - Comparer la MAE en points de pourcentage à celle de modèles naïfs entraînés sur les mêmes plis (moyenne et médiane). Évaluer aussi le R² et la généralisation par ville.
  - Interprétation des prédictions via l'importance des variables et les valeurs **SHAP**.
- **Critères Applicatifs :**
  - Application web déployée et accessible en ligne (Streamlit).
  - Affichage cartographique des zones de chalandise recommandées et de la densité de concurrents par type de cuisine.

## 6. Conditions de collecte et limites

Lors de la consultation des [conditions d'utilisation de Glovo Maroc](https://glovoapp.com/docs/fr/legal/terms/), aucune interdiction explicite de consultation automatisée n'a été relevée, ce qui ne vaut pas autorisation formelle de réutilisation massive. L'équipe respecte strictement `robots.txt` et interrompt immédiatement toute requête en cas de refus d'accès (HTTP 403, comme constaté sur TripAdvisor) ou de protection anti-automatisation.
