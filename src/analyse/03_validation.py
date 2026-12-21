"""Audit reproductible des prédictions et du classement spatial, sans réseau."""
from pathlib import Path
from importlib import import_module
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from recommandation_sig import POIDS_DEFAUT, calculer_grille_opportunite

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "models"


def analyse_ml(df):
    ml = import_module("02_modelisation")
    X = ml.construire_features_pre_ouverture(df)
    y = df.note_pct.to_numpy()
    models = ml.definir_modeles()
    result = {}
    for label, cv in [("CV5", KFold(5, shuffle=True, random_state=42)),
                      ("ville", GroupKFold(5))]:
        splits = list(cv.split(X, y, df.ville if label == "ville" else None))
        errors = [abs(y - cross_val_predict(models[k], X, y, cv=splits))
                  for k in ["Naïf (Médiane)", "Huber (L1/L2)"]]
        delta = errors[0] - errors[1]
        cities = pd.Series(delta).groupby(df.ville).agg(["sum", "size"])
        rng = np.random.default_rng(42)
        idx = rng.integers(len(cities), size=(10000, len(cities)))
        draws = cities["sum"].values[idx].sum(1) / cities["size"].values[idx].sum(1)
        result[label] = dict(mediane=errors[0].mean(), huber=errors[1].mean(),
                             gain=delta.mean(), intervalle95=np.quantile(draws, [.025, .975]).tolist())
    return result


def sensibilite():
    osm = pd.read_csv(DATA / "restaurants_osm_univers.csv")
    pois = pd.read_csv(ROOT / "data/raw/pois_osm.csv")
    rows = []
    for ville in sorted(osm.ville.unique()):
        def top(weights):
            grid = calculer_grille_opportunite(osm, pois, ville, poids=weights)
            return list(grid.head(5)[["latitude", "longitude"]].itertuples(index=False, name=None))
        ref = top(POIDS_DEFAUT)
        for key, weight in POIDS_DEFAUT.items():
            for change in (-.1, .1):
                alt = top({**POIDS_DEFAUT, key: weight + change})
                rows.append([ville, key, change, len(ref), len(set(ref) & set(alt)),
                             int(ref[0] == alt[0])])
    data = pd.DataFrame(rows, columns=["ville", "critere", "variation", "taille", "communs", "premier"])
    data.to_csv(OUT / "sensibilite_sig.csv", index=False)
    print(data.groupby("critere")[["communs", "premier"]].mean(), data.sum(numeric_only=True))


if __name__ == "__main__":
    df = pd.read_csv(DATA / "restaurants_modelisation.csv")
    res = analyse_ml(df)
    print(res, flush=True)
    (OUT / "incertitude.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    sensibilite()
