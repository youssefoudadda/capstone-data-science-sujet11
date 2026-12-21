"""Modélisation ML pré-ouverture, validation croisée et interprétabilité SHAP."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

RACINE = Path(__file__).resolve().parents[2]
DATA_PROCESSED = RACINE / "data" / "processed"
FIGURES_DIR = RACINE / "rapport" / "figures"
MODELS_DIR = RACINE / "models"

FEATURES_NUM = [
    "densite_concurrents_500m",
    "densite_meme_categorie_osm_500m",
    "distance_universite_km",
    "distance_pole_activite_km",
    "distance_centre_km",
    "ratio_meme_categorie_500m",
    "log_densite_concurrents",
    "proximite_centre_inv",
    "population_500m",
    "log_population_500m",
    "concurrents_par_1000hab",
]
FEATURES_CAT = ["categorie_osm_match", "ville", "cuisine_principale"]

# Colonnes post-ouverture ou d'identification exclues des features
COLONNES_EXCLUES = {
    "url_glovo", "nom", "note_brute", "note_pct", "avis_brut", "nombre_avis_min",
    "avis_approx", "source", "date_collecte", "id_glovo", "id_point", "statut_affiche",
    "secteurs_observes", "nb_secteurs", "conflit_fiche", "categories_glovo",
    "osm_id_match", "nom_osm_match", "score_match", "statut_match", "lat_osm", "lon_osm",
    "overture_id_match", "nom_overture_match", "overture_taxonomy", "score_match_overture",
    "latitude", "longitude", "source_position", "osm_id_self", "densite_meme_cuisine_glovo_500m",
    "population_1000m",
}

NOMS_LISIBLES = {
    "densite_concurrents_500m": "Densité concurrents OSM (500 m)",
    "densite_meme_categorie_osm_500m": "Densité même catégorie OSM (500 m)",
    "distance_universite_km": "Distance université (km)",
    "distance_pole_activite_km": "Distance pôle d'activité (km)",
    "distance_centre_km": "Distance centre-ville (km)",
    "ratio_meme_categorie_500m": "Ratio même catégorie (500 m)",
    "log_densite_concurrents": "log(1 + densité concurrents)",
    "proximite_centre_inv": "Proximité centre (1 / (1 + d))",
    "population_500m": "Population WorldPop (500 m)",
    "log_population_500m": "log(1 + population 500 m)",
    "concurrents_par_1000hab": "Concurrents / 1 000 hab. (500 m)",
    "missingindicator_distance_universite_km": "Absence d'université OSM dans la ville",
    "missingindicator_population_500m": "Population WorldPop manquante",
}


def construire_features_pre_ouverture(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables pré-ouverture à partir des indicateurs spatiaux et WorldPop."""
    out = df.copy()
    dens_tot = pd.to_numeric(out["densite_concurrents_500m"], errors="coerce").fillna(0.0)
    dens_cat = pd.to_numeric(out["densite_meme_categorie_osm_500m"], errors="coerce").fillna(0.0)
    dist_c = pd.to_numeric(out["distance_centre_km"], errors="coerce")
    if "population_500m" in out.columns:
        pop_500 = pd.to_numeric(out["population_500m"], errors="coerce")
    else:
        pop_500 = pd.Series(np.nan, index=out.index)

    out["ratio_meme_categorie_500m"] = dens_cat / (dens_tot + 1.0)
    out["log_densite_concurrents"] = np.log1p(dens_tot)
    out["proximite_centre_inv"] = 1.0 / (1.0 + dist_c.clip(lower=0.0))
    out["population_500m"] = pop_500
    out["log_population_500m"] = np.log1p(pop_500.clip(lower=0.0))
    out["concurrents_par_1000hab"] = 1000.0 * dens_tot / (pop_500.clip(lower=0.0) + 100.0)

    colonnes_x = FEATURES_NUM + FEATURES_CAT
    assert not (set(colonnes_x) & COLONNES_EXCLUES), "Fuite détectée dans les features !"
    return out[colonnes_x]


def creer_preprocesseur(standardiser: bool = True) -> ColumnTransformer:
    """Crée un ColumnTransformer sans fuite de données."""
    etapes_num = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if standardiser:
        etapes_num.append(("scaler", StandardScaler()))

    trans_cat = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Non renseignée")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(etapes_num), FEATURES_NUM),
        ("cat", trans_cat, FEATURES_CAT),
    ], verbose_feature_names_out=False)


def definir_modeles() -> dict:
    """Retourne les 2 baselines naïves et 4 familles de modèles L1/robustes comparés."""
    return {
        "Naïf (Médiane)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=False)),
            ("model", DummyRegressor(strategy="median")),
        ]),
        "Naïf (Moyenne)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=False)),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "Huber (L1/L2)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=True)),
            ("model", HuberRegressor(epsilon=1.1, alpha=10.0, max_iter=500)),
        ]),
        "Random Forest (L1)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=False)),
            ("model", RandomForestRegressor(
                criterion="absolute_error", n_estimators=200, max_depth=5,
                min_samples_leaf=5, random_state=42, n_jobs=-1,
            )),
        ]),
        "XGBoost (L1)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=False)),
            ("model", XGBRegressor(
                objective="reg:absoluteerror", n_estimators=120, max_depth=3,
                learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5, reg_lambda=5.0, random_state=42, verbosity=0, n_jobs=1,
            )),
        ]),
        "LightGBM (L1)": Pipeline([
            ("prep", creer_preprocesseur(standardiser=False)),
            ("model", LGBMRegressor(
                objective="regression_l1", n_estimators=120, max_depth=3, num_leaves=7,
                learning_rate=0.05, min_child_samples=15, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=1,
            )),
        ]),
    }


def evaluer_cv(pipe, X, y, cv, groups=None):
    """Calcule les métriques hors-pli et la dispersion par pli."""
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=scoring, n_jobs=1)
    preds = cross_val_predict(pipe, X, y, cv=cv, groups=groups, n_jobs=1)
    return {
        "mae_oof": float(mean_absolute_error(y, preds)),
        "rmse_oof": float(np.sqrt(mean_squared_error(y, preds))),
        "r2_oof": float(r2_score(y, preds)),
        "mae_fold_mean": float(-res["test_mae"].mean()),
        "mae_fold_std": float(res["test_mae"].std()),
        "preds_oof": preds,
    }


def nom_lisible(col_brute: str) -> str:
    """Rend les noms encodés plus lisibles sur les graphiques SHAP."""
    if col_brute in NOMS_LISIBLES:
        return NOMS_LISIBLES[col_brute]
    for prefixe, label in (("categorie_osm_match_", "OSM : "),
                           ("ville_", "Ville : "),
                           ("cuisine_principale_", "Cuisine : ")):
        if col_brute.startswith(prefixe):
            return label + col_brute[len(prefixe):]
    return col_brute


def generer_figures_modelisation(comp_df: pd.DataFrame, y: pd.Series, preds_best: np.ndarray,
                                 best_name: str, shap_vals: np.ndarray, X_shap_df: pd.DataFrame,
                                 tree_name: str) -> None:
    """Génère les 4 figures d'évaluation et d'interprétabilité dans rapport/figures/."""
    # Figure 7 : Comparaison des modèles (KFold 5-fold vs GroupKFold)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y_pos = np.arange(len(comp_df))
    h = 0.36
    b1 = ax.barh(y_pos - h / 2, comp_df["MAE_CV5"], height=h, color="#1f77b4", label="KFold 5 plis")
    b2 = ax.barh(y_pos + h / 2, comp_df["MAE_GroupKFold"], height=h, color="#ff7f0e", label="GroupKFold (par ville)")
    mae_naif = float(comp_df.loc["Naïf (Médiane)", "MAE_CV5"])
    ax.axvline(mae_naif, color="#d62728", linestyle="--", linewidth=1.6,
               label=f"Référence Naïf Médiane ({mae_naif:.2f} pts)")
    for b in list(b1) + list(b2):
        w = b.get_width()
        ax.text(w + 0.05, b.get_y() + b.get_height() / 2, f"{w:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp_df.index)
    ax.invert_yaxis()
    ax.set_xlim(0, max(comp_df["MAE_CV5"].max(), comp_df["MAE_GroupKFold"].max()) * 1.18)
    ax.set_xlabel("MAE hors-pli (points de pourcentage Glovo)")
    ax.set_title("Comparaison des modèles et baselines (validation croisée 5-fold et spatiale)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_comparaison_modeles.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 8 : Prédictions hors-pli vs réel + résidus
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    axes[0].scatter(y, preds_best, alpha=0.6, s=28, color="#1f77b4", edgecolors="white", linewidth=0.4)
    axes[0].plot([45, 100], [45, 100], "r--", linewidth=1.6, label="Idéal (y = x)")
    axes[0].set_xlim(45, 102)
    axes[0].set_ylim(75, 102)
    axes[0].set_xlabel("Note réelle Glovo (%)")
    axes[0].set_ylabel("Note prédite hors-pli (%)")
    axes[0].set_title(f"{best_name} : Prédictions hors-pli vs réel")
    axes[0].legend()

    residus = y.values - preds_best
    axes[1].hist(residus, bins=25, color="#2ca02c", alpha=0.75, edgecolor="white")
    axes[1].axvline(0, color="#d62728", linestyle="--", linewidth=1.6)
    axes[1].set_xlabel("Résidu (réel - prédit, en points)")
    axes[1].set_ylabel("Effectif")
    axes[1].set_title(f"Distribution des résidus (médiane = {np.median(residus):+.2f} pts)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_predictions_vs_reel.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 9 : SHAP bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_shap_df, plot_type="bar", max_display=15, show=False)
    plt.title(f"Importance globale SHAP — Top 15 variables ({tree_name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 10 : SHAP beeswarm
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_shap_df, max_display=15, show=False)
    plt.title(f"Impact directionnel SHAP ({tree_name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "restaurants_modelisation.csv")
    X = construire_features_pre_ouverture(df)
    y = pd.to_numeric(df["note_pct"], errors="coerce")
    groups = df["ville"]

    print(f"Jeu d'entraînement : {len(X)} restaurants, {X.shape[1]} variables pré-ouverture, {groups.nunique()} villes.")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)

    modeles = definir_modeles()
    lignes_comp = []
    preds_cv_dict = {}

    for nom, pipe in modeles.items():
        ev_kf = evaluer_cv(pipe, X, y, kf)
        ev_gkf = evaluer_cv(pipe, X, y, gkf, groups=groups)
        preds_cv_dict[nom] = ev_kf["preds_oof"]
        lignes_comp.append({
            "Modele": nom,
            "MAE_CV5": round(ev_kf["mae_oof"], 3),
            "MAE_CV5_std": round(ev_kf["mae_fold_std"], 3),
            "RMSE_CV5": round(ev_kf["rmse_oof"], 3),
            "R2_CV5": round(ev_kf["r2_oof"], 4),
            "MAE_GroupKFold": round(ev_gkf["mae_oof"], 3),
            "RMSE_GroupKFold": round(ev_gkf["rmse_oof"], 3),
            "R2_GroupKFold": round(ev_gkf["r2_oof"], 4),
        })
        print(f"  {nom:18s} | CV5 MAE={ev_kf['mae_oof']:.3f} (±{ev_kf['mae_fold_std']:.3f}) R²={ev_kf['r2_oof']:+.4f} "
              f"| GroupCV MAE={ev_gkf['mae_oof']:.3f} R²={ev_gkf['r2_oof']:+.4f}")

    comp_df = pd.DataFrame(lignes_comp).set_index("Modele").sort_values("MAE_CV5")
    comp_df.to_csv(MODELS_DIR / "model_comparison.csv", encoding="utf-8-sig")

    # Sélection du meilleur modèle ML à R² CV5 positif (hors baselines naïves)
    ml_only = comp_df.drop(index=["Naïf (Médiane)", "Naïf (Moyenne)"], errors="ignore")
    positifs = ml_only[ml_only["R2_CV5"] > 0]
    best_name = str((positifs if len(positifs) else ml_only).index[0])
    best_pipe = modeles[best_name]
    best_pipe.fit(X, y)
    joblib.dump(best_pipe, MODELS_DIR / "best_pipeline.joblib")
    print(f"\nModèle retenu en CV5 : {best_name} -> sauvegardé dans models/best_pipeline.joblib")

    # Interprétation SHAP sur le meilleur modèle à base d'arbres (repli sur RF si TreeExplainer incompatible)
    tree_candidates = [m for m in ("XGBoost (L1)", "Random Forest (L1)", "LightGBM (L1)") if m in ml_only.index]
    best_tree_name = min(tree_candidates, key=lambda m: comp_df.loc[m, "MAE_CV5"])
    ordre_shap = [best_tree_name] + [m for m in ("Random Forest (L1)", "LightGBM (L1)") if m != best_tree_name]
    shap_vals = None
    for cand_shap in ordre_shap:
        tree_pipe = modeles[cand_shap]
        tree_pipe.fit(X, y)
        X_trans = tree_pipe.named_steps["prep"].transform(X)
        noms_trans = [nom_lisible(c) for c in tree_pipe.named_steps["prep"].get_feature_names_out()]
        X_shap_df = pd.DataFrame(X_trans, columns=noms_trans)
        try:
            explainer = shap.TreeExplainer(tree_pipe.named_steps["model"])
            shap_vals = explainer.shap_values(X_shap_df)
            best_tree_name = cand_shap
            break
        except Exception as exc:
            print(f"SHAP TreeExplainer indisponible pour {cand_shap} ({exc}), essai suivant...")
    if shap_vals is None:
        raise RuntimeError("Aucun modèle d'arbres compatible avec SHAP TreeExplainer.")

    mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=noms_trans).sort_values(ascending=False)

    generer_figures_modelisation(
        comp_df, y, preds_cv_dict[best_name], best_name, shap_vals, X_shap_df, best_tree_name
    )

    mae_naif_med = float(comp_df.loc["Naïf (Médiane)", "MAE_CV5"])
    mae_best = float(comp_df.loc[best_name, "MAE_CV5"])
    ref = mean_absolute_error(y, preds_cv_dict["Naïf (Médiane)"])
    gain_rel_pct = round(100.0 * (ref - mean_absolute_error(y, preds_cv_dict[best_name])) / ref, 2)

    summary = {
        "n_observations": int(len(X)),
        "n_villes": int(groups.nunique()),
        "features_num": FEATURES_NUM,
        "features_cat": FEATURES_CAT,
        "colonnes_transformees": int(X_shap_df.shape[1]),
        "meilleur_modele": best_name,
        "modele_shap": best_tree_name,
        "mae_naif_mediane_cv5": mae_naif_med,
        "mae_meilleur_cv5": mae_best,
        "gain_relatif_vs_mediane_pct": gain_rel_pct,
        "top_10_shap": {k: round(float(v), 4) for k, v in mean_abs_shap.head(10).items()},
        "comparaison": comp_df.reset_index().to_dict("records"),
    }
    (MODELS_DIR / "modeling_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Gain relatif vs Naïf (Médiane) : {gain_rel_pct:+.2f} %")
    print("Top 5 SHAP :", list(summary["top_10_shap"].items())[:5])


if __name__ == "__main__":
    main()
