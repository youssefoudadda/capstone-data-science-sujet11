"""Analyse exploratoire des données (EDA) et génération des graphiques."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

RACINE = Path(__file__).resolve().parents[2]
DATA_RAW = RACINE / "data" / "raw"
DATA_PROCESSED = RACINE / "data" / "processed"
FIGURES_DIR = RACINE / "rapport" / "figures"
MODELS_DIR = RACINE / "models"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "axes.titlesize": 12})


def charger_donnees():
    """Charge les quatre fichiers d'entrée en lecture seule."""
    glovo = pd.read_csv(DATA_RAW / "glovo_raw.csv")
    osm = pd.read_csv(DATA_PROCESSED / "restaurants_osm_univers.csv")
    modele = pd.read_csv(DATA_PROCESSED / "restaurants_modelisation.csv")
    bilan = pd.read_csv(DATA_PROCESSED / "bilan_villes.csv")
    return glovo, osm, modele, bilan


def figure_01_distribution_note(glovo: pd.DataFrame, modele: pd.DataFrame) -> dict:
    """Compare la distribution de note_pct entre toutes les fiches Glovo et le jeu géolocalisé."""
    notes_all = pd.to_numeric(glovo["note_pct"], errors="coerce").dropna()
    notes_mod = pd.to_numeric(modele["note_pct"], errors="coerce").dropna()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bins = np.arange(20, 103, 3)
    axes[0].hist(notes_all, bins=bins, density=True, alpha=0.55, color="#1f77b4",
                 edgecolor="white", label=f"Glovo notées (n={len(notes_all)})")
    axes[0].hist(notes_mod, bins=bins, density=True, alpha=0.55, color="#ff7f0e",
                 edgecolor="white", label=f"Jeu géolocalisé (n={len(notes_mod)})")
    axes[0].axvline(notes_all.median(), color="#1f77b4", linestyle="--", linewidth=1.8,
                    label=f"Médiane Glovo ({notes_all.median():.0f} %)")
    axes[0].axvline(notes_mod.median(), color="#d62728", linestyle=":", linewidth=2.0,
                    label=f"Médiane géolocalisée ({notes_mod.median():.0f} %)")
    axes[0].set_title("Distribution comparée de la cible (note_pct)")
    axes[0].set_xlabel("Pourcentage de recommandation Glovo (%)")
    axes[0].set_ylabel("Densité")
    axes[0].legend(fontsize=9)

    comp_df = pd.DataFrame({
        "note_pct": pd.concat([notes_all, notes_mod], ignore_index=True),
        "Sous-ensemble": (["Toutes notes Glovo"] * len(notes_all)) + (["Appariées OSM"] * len(notes_mod)),
    })
    sns.boxplot(data=comp_df, x="Sous-ensemble", y="note_pct", hue="Sous-ensemble",
                palette=["#1f77b4", "#ff7f0e"], legend=False, ax=axes[1])
    axes[1].set_title("Effet plafond et biais de sélection (boîtes à moustaches)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Note Glovo (%)")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_distribution_note_pct.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "glovo_notees": {
            "n": int(len(notes_all)),
            "moyenne": round(float(notes_all.mean()), 2),
            "ecart_type": round(float(notes_all.std()), 2),
            "mediane": float(notes_all.median()),
            "q25": float(notes_all.quantile(0.25)),
            "q75": float(notes_all.quantile(0.75)),
            "min": float(notes_all.min()),
            "max": float(notes_all.max()),
        },
        "jeu_modelisation": {
            "n": int(len(notes_mod)),
            "moyenne": round(float(notes_mod.mean()), 2),
            "ecart_type": round(float(notes_mod.std()), 2),
            "mediane": float(notes_mod.median()),
            "q25": float(notes_mod.quantile(0.25)),
            "q75": float(notes_mod.quantile(0.75)),
            "min": float(notes_mod.min()),
            "max": float(notes_mod.max()),
        },
    }


def figure_02_couverture_villes(bilan: pd.DataFrame) -> list:
    """Barres horizontales côte à côte des top 12 villes (Glovo notées vs OSM)."""
    top = bilan.sort_values("notes_glovo", ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top))
    h = 0.38

    fig, ax = plt.subplots(figsize=(11, 6.5))
    b1 = ax.barh(y - h / 2, top["notes_glovo"], height=h, color="#2ca02c", label="Fiches Glovo notées")
    b2 = ax.barh(y + h / 2, top["osm_toutes_categories"], height=h, color="#1f77b4", label="Établissements OSM (4 classes)")

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 20, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 20, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(top["ville"])
    ax.set_xlabel("Effectif (séries distinctes, ne pas additionner)")
    ax.set_title("Top 12 villes par nombre de fiches Glovo notées vs univers OSM")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_couverture_villes_glovo_osm.png", bbox_inches="tight")
    plt.close(fig)

    return top[["ville", "url_glovo", "notes_glovo", "osm_toutes_categories", "notes_avec_position_candidate"]].to_dict("records")


def figure_03_categories_osm(osm: pd.DataFrame) -> dict:
    """Répartition des objets OSM par classe et par géométrie (point vs polygone)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cat_counts = osm["categorie_osm"].value_counts().sort_values()
    bars = axes[0].barh(cat_counts.index, cat_counts.values, color="#4c72b0")
    for bar, val in zip(bars, cat_counts.values):
        axes[0].text(val + 40, bar.get_y() + bar.get_height() / 2, f"{val} ({100*val/len(osm):.1f} %)",
                     va="center", fontsize=9)
    axes[0].set_xlim(0, cat_counts.max() * 1.25)
    axes[0].set_title(f"Répartition des {len(osm)} objets OSM par catégorie")
    axes[0].set_xlabel("Nombre d'objets")

    geom_counts = osm.groupby(["categorie_osm", "source_geom"]).size().unstack(fill_value=0)
    geom_counts = geom_counts.loc[cat_counts.index]
    geom_counts.plot(kind="barh", stacked=True, color={"point": "#55a868", "polygone": "#dd8452"}, ax=axes[1])
    axes[1].set_title("Origine géométrique par catégorie (points vs polygones)")
    axes[1].set_xlabel("Nombre d'objets")
    axes[1].set_ylabel("")
    axes[1].legend(title="Géométrie")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_categories_osm_et_geometrie.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "par_categorie": osm["categorie_osm"].value_counts().to_dict(),
        "par_geometrie": osm["source_geom"].value_counts().to_dict(),
    }


def figure_04_variables_spatiales(modele: pd.DataFrame) -> dict:
    """Nuages de points avec régression linéaire simple et corrélation de Spearman."""
    vars_x = [
        ("densite_concurrents_500m", "Densité de concurrents OSM (500 m)"),
        ("distance_centre_km", "Distance au centre de la ville (km)"),
        ("distance_universite_km", "Distance à l'université la plus proche (km)"),
        ("population_500m", "Population WorldPop 2025 (500 m)") if "population_500m" in modele.columns else ("distance_pole_activite_km", "Distance au pôle d'activité le plus proche (km)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    correlations = {}

    for ax, (col, label) in zip(axes.flat, vars_x):
        sub = modele[[col, "note_pct"]].dropna()
        rho, pval = spearmanr(sub[col], sub["note_pct"])
        correlations[col] = {"spearman_rho": round(float(rho), 4), "p_value": round(float(pval), 4), "n": int(len(sub))}

        ax.scatter(sub[col], sub["note_pct"], alpha=0.55, s=28, color="#1f77b4", edgecolors="white", linewidth=0.4)
        if sub[col].nunique() > 1:
            z = np.polyfit(sub[col], sub["note_pct"], 1)
            xs = np.linspace(sub[col].min(), sub[col].max(), 100)
            ax.plot(xs, np.poly1d(z)(xs), color="#d62728", linewidth=1.8, linestyle="--",
                    label=f"Tendance (pente={z[0]:.2f})")
            ax.legend(loc="lower right", fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylabel("Note Glovo (%)")
        ax.set_title(f"{label}\nSpearman ρ = {rho:+.3f} (p = {pval:.3f}, n = {len(sub)})")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_variables_spatiales_vs_note.png", bbox_inches="tight")
    plt.close(fig)
    return correlations


def figure_05_matrice_correlation(modele: pd.DataFrame) -> None:
    """Heatmap des corrélations de Spearman sur les variables pré-ouverture."""
    df = modele.copy()
    df["ratio_meme_categorie_500m"] = df["densite_meme_categorie_osm_500m"] / (df["densite_concurrents_500m"] + 1.0)
    cols = [
        "note_pct",
        "densite_concurrents_500m",
        "densite_meme_categorie_osm_500m",
        "ratio_meme_categorie_500m",
        "distance_centre_km",
        "distance_universite_km",
        "distance_pole_activite_km",
    ]
    if "population_500m" in df.columns:
        cols.append("population_500m")
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.6, ax=ax)
    ax.set_title("Matrice de corrélation (Spearman) — variables spatiales pré-ouverture")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_matrice_correlation.png", bbox_inches="tight")
    plt.close(fig)


def figure_06_carte_metropoles(osm: pd.DataFrame, modele: pd.DataFrame) -> None:
    """Carte exploratoire de 3 métropoles : univers OSM en fond + fiches Glovo notées."""
    villes = ["Casablanca", "Rabat", "Marrakech"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    sc = None

    for ax, ville in zip(axes, villes):
        o = osm[osm["ville"] == ville]
        m = modele[modele["ville"] == ville]
        ax.scatter(o["longitude"], o["latitude"], s=7, color="#bdbdbd", alpha=0.45, label=f"OSM ({len(o)})")
        sc = ax.scatter(m["longitude"], m["latitude"], c=m["note_pct"], cmap="RdYlGn",
                        vmin=70, vmax=100, s=42, edgecolors="#222222", linewidth=0.5,
                        label=f"Glovo appariés ({len(m)})", zorder=3)
        ax.set_title(f"{ville}\n({len(o)} OSM | {len(m)} notés localisés)")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.legend(loc="lower left", fontsize=8)

    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02)
        cbar.set_label("Note Glovo (%)")

    fig.suptitle("Répartition spatiale dans les 3 métropoles initiales (univers OSM et fiches notées)", y=1.02)
    fig.savefig(FIGURES_DIR / "06_carte_offre_3_metropoles.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    glovo, osm, modele, bilan = charger_donnees()
    print(f"Données chargées : Glovo={len(glovo)}, OSM={len(osm)}, Modélisation={len(modele)}")

    stats_notes = figure_01_distribution_note(glovo, modele)
    top_villes = figure_02_couverture_villes(bilan)
    stats_osm = figure_03_categories_osm(osm)
    corrs = figure_04_variables_spatiales(modele)
    figure_05_matrice_correlation(modele)
    figure_06_carte_metropoles(osm, modele)

    summary = {
        "effectifs": {
            "glovo_urls": int(len(glovo)),
            "glovo_avec_note": int(pd.to_numeric(glovo["note_pct"], errors="coerce").notna().sum()),
            "osm_univers": int(len(osm)),
            "jeu_modelisation": int(len(modele)),
            "villes_glovo": int(bilan["ville"].nunique()),
            "villes_modelisation": int(modele["ville"].nunique()),
        },
        "distribution_note_pct": stats_notes,
        "osm": stats_osm,
        "correlations_spearman": corrs,
        "valeurs_manquantes_modelisation": {
            col: int(modele[col].isna().sum())
            for col in modele.columns if modele[col].isna().sum() > 0
        },
        "top_12_villes": top_villes,
    }
    (MODELS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("EDA terminée : 6 figures dans rapport/figures/ et résumé dans models/eda_summary.json")


if __name__ == "__main__":
    main()
