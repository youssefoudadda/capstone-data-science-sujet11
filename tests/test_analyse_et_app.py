"""
Tests unitaires pour l'analyse pré-ouverture, le moteur SIG et les 5 pages Streamlit (AppTest).
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parents[1]
ANALYSE_DIR = RACINE / "src" / "analyse"
if str(ANALYSE_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSE_DIR))

import recommandation_sig as sig  # noqa: E402

spec = importlib.util.spec_from_file_location("mod_02", ANALYSE_DIR / "02_modelisation.py")
mod_02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod_02)


class TestAnalyseEtSIG(unittest.TestCase):
    def test_features_pre_ouverture_sans_fuite(self):
        df = pd.read_csv(RACINE / "data" / "processed" / "restaurants_modelisation.csv")
        X = mod_02.construire_features_pre_ouverture(df)
        self.assertEqual(len(X), len(df))
        self.assertTrue(set(X.columns).isdisjoint(mod_02.COLONNES_EXCLUES))
        self.assertIn("ratio_meme_categorie_500m", X.columns)

    def test_polygone_chalandise_ferme(self):
        poly = sig.generer_polygone_chalandise(33.59, -7.615, rayon_m=500.0, n_points=16)
        self.assertEqual(len(poly), 17)
        self.assertEqual(poly[0], poly[-1])

    def test_grille_opportunite_renormalise_sans_universite(self):
        osm = pd.DataFrame([
            {"ville": "TestVille", "categorie_osm": "restaurant", "latitude": 33.590, "longitude": -7.615},
            {"ville": "TestVille", "categorie_osm": "cafe", "latitude": 33.595, "longitude": -7.610},
        ])
        pois = pd.DataFrame([
            {"ville": "TestVille", "type_poi": "pole_activite", "latitude": 33.592, "longitude": -7.612},
        ])
        grille = sig.calculer_grille_opportunite(osm, pois, "TestVille", categorie_cible="restaurant", pas_m=500.0)
        self.assertGreater(len(grille), 0)
        self.assertTrue(grille["distance_universite_km"].isna().all())
        self.assertTrue(grille["score_opportunite"].between(0, 100).all())


class TestStreamlitApp(unittest.TestCase):
    def test_toutes_les_pages_sans_exception(self):
        app_path = str(RACINE / "app" / "streamlit_app.py")
        at = AppTest.from_file(app_path, default_timeout=20).run()
        self.assertFalse(at.exception, f"Page 1 exception: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 4)

        for page_rel in (
            "app_pages/02_carte_offre.py",
            "app_pages/03_implantation.py",
            "app_pages/04_modelisation.py",
            "app_pages/05_simulateur.py",
        ):
            at.switch_page(page_rel).run(timeout=20)
            self.assertFalse(at.exception, f"{page_rel} exception: {at.exception}")

        # Tester la soumission du simulateur sur la page 5
        at.form_submit_button[0].click().run(timeout=20)
        self.assertFalse(at.exception, f"Simulateur submit exception: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 3)


if __name__ == "__main__":
    unittest.main()
