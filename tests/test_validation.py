import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestValidation(unittest.TestCase):
    def test_coherence_sources(self):
        data = pd.read_csv(ROOT / "data/processed/restaurants_modelisation.csv")
        self.assertEqual((len(data), data.url_glovo.nunique(), data.ville.nunique()), (700, 700, 30))
        self.assertEqual(data.source_position.value_counts().to_dict(),
                         {"appariement_osm": 249, "appariement_overture": 451})
        self.assertTrue(data[["note_pct", "population_500m", "latitude", "longitude"]].notna().all().all())
        audit = pd.read_csv(ROOT / "rapport/revue_appariements.csv")
        self.assertEqual(audit.url_glovo.tolist(), data.sample(50, random_state=42).url_glovo.tolist())
        self.assertEqual(audit.motif_reserve.notna().sum(), 10)

    def test_gains_sur_predictions_non_arrondies(self):
        models = ROOT / "models"
        metrics = pd.read_csv(models / "model_comparison.csv", index_col=0)
        result = json.loads((models / "incertitude.json").read_text(encoding="utf8"))
        summary = json.loads((models / "modeling_summary.json").read_text(encoding="utf8"))
        for label, col in [("CV5", "MAE_CV5"), ("ville", "MAE_GroupKFold")]:
            r = result[label]
            self.assertAlmostEqual(metrics.loc["Huber (L1/L2)", col], r["huber"], places=3)
            self.assertAlmostEqual(metrics.loc["Naïf (Médiane)", col], r["mediane"], places=3)
            self.assertAlmostEqual(r["mediane"] - r["huber"], r["gain"])
            self.assertLess(r["intervalle95"][0], 0)
            self.assertGreater(r["intervalle95"][1], 0)
        cv = result["CV5"]
        self.assertEqual(round(100 * cv["gain"] / cv["mediane"], 2),
                         summary["gain_relatif_vs_mediane_pct"])

    def test_scenarios(self):
        s = pd.read_csv(ROOT / "models/sensibilite_sig.csv")
        self.assertEqual(s.groupby("ville").size().tolist(), [10] * 31)
        self.assertFalse(s.duplicated(["ville", "critere", "variation"]).any())
        self.assertEqual((s.premier.sum(), s.communs.sum()), (255, 1371))
        self.assertTrue(s.communs.between(0, s.taille).all())
