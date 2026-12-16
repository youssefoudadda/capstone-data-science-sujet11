# Dictionnaire des données — Sujet 11

Les valeurs absentes sont conservées vides (`NaN`). Les dates sont au format ISO. Les données Glovo (regroupées par URL) et les données OpenStreetMap (uniques par géométrie et identifiant) ne sont jamais additionnées dans un même total.

| Champ | Type et unité | Définition et provenance |
|---|---|---|
| `source`, `date_collecte` | texte, date | Glovo ou OSM via Geofabrik, jour de lecture ou d’extraction locale |
| `nom`, `ville` | texte | Titre de l’établissement et ville étudiée (zone rectangulaire OSM / liste Glovo) |
| `url_glovo`, `texte_brut` | texte | Lien public sans paramètres et libellé brut relevé sur la carte |
| `note_brute`, `note_pct` | texte, entier (%) | Pourcentage de recommandation affiché sur Glovo (0–100 %) |
| `avis_brut`, `nombre_avis_min`, `avis_approx` | texte, entier, booléen | Compteur affiché, borne inférieure (`k+` converti) et indicateur d’arrondi |
| `conflit_fiche` | booléen | Écart éventuel de nom, note ou compteur entre plusieurs relevés d’une URL |
| `secteurs_observes`, `nb_secteurs` | texte, entier | Secteurs de livraison où l’enseigne apparaît (non utilisé avant ouverture) |
| `categories_glovo`, `cuisine_principale` | texte | Étiquettes de cuisine Glovo conservées sans inférence à partir du nom (`cuisine_principale` renseignée à 30,5 % sur les 249 fiches modélisées) |
| `id_glovo`, `id_point`, `statut_affiche` | texte | Identifiants internes d'extraction Glovo ; `statut_affiche` est entièrement vide (`NaN`) dans le jeu consolidé |
| `osm_id`, `source_geom`, `categorie_osm` | texte | Identifiant OSM, géométrie (`point` ou `polygone`) et classe (`cafe`, `restaurant`, `fast_food`, `bakery`, `bakery;cafe`) |
| `type_poi` | texte | `universite` ou `pole_activite` selon les classes définies dans `src/collecte/config.py` |
| `latitude`, `longitude` | décimaux (degrés WGS84) | Coordonnées géographiques exactes de l’objet OSM apparié |
| `statut_match`, `score_match` | texte, réel (0–100) | Décision d’appariement (`apparie` si score ≥ 95 et marge ≥ 5) |
| `osm_id_match`, `nom_osm_match`, `categorie_osm_match` | texte | Identifiant, nom et catégorie OSM de l’établissement retenu |
| `source_position`, `osm_id_self` | texte | Origine de la position (`appariement_osm`) et identifiant exclu du calcul de ses propres voisins |
| `densite_concurrents_500m` | entier | Nombre d’établissements OSM toutes catégories dans un rayon de 500 m |
| `densite_meme_categorie_osm_500m` | entier | Nombre de voisins OSM de même catégorie dans un rayon de 500 m |
| `densite_meme_cuisine_glovo_500m` | entier | Voisins Glovo localisés partageant `cuisine_principale` dans 500 m (69,5 % `NaN`) |
| `distance_centre_km` | réel (km) | Distance géodésique (Haversine) au centre configuré de la ville |
| `distance_universite_km`, `distance_pole_activite_km` | réels (km) | Distance au plus proche POI université ou pôle d’activité en projection plane métrique locale (centroides polygones OSM calculés en UTM 29N `EPSG:32629`) |
