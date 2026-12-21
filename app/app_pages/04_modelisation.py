"""Page 4 : Comparaison des modèles ML, validation croisée et interprétabilité SHAP."""
import streamlit as st

import utils

_, _, mod, comp = utils.charger_resumes_json()

st.caption(f"Évaluation stricte sur variables pré-ouverture uniquement (n = {mod['n_observations']} restaurants, {mod['n_villes']} villes).")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Meilleur modèle ML", mod["meilleur_modele"], border=True, height="stretch")
c2.metric("MAE CV 5-fold (meilleur)", f"{mod['mae_meilleur_cv5']:.3f} pts", border=True, height="stretch")
c3.metric("MAE Naïf (Médiane)", f"{mod['mae_naif_mediane_cv5']:.3f} pts", border=True, height="stretch")
c4.metric(
    "Gain vs Naïf (Médiane)",
    f"{mod['gain_relatif_vs_mediane_pct']:+.2f} %",
    border=True,
    height="stretch",
    help="Un gain négatif signifie que le modèle spatial ne bat pas la médiane naïve en MAE.",
)

if float(mod["gain_relatif_vs_mediane_pct"]) > 0:
    st.info(
        f"En optimisant la perte L1/robuste adaptée à l'asymétrie des notes (médiane à 93 %), "
        f"les modèles ML surpassent la baseline Naïf (Médiane) en MAE CV5 ({mod['mae_meilleur_cv5']:.3f} vs "
        f"{mod['mae_naif_mediane_cv5']:.3f} pts, soit {mod['gain_relatif_vs_mediane_pct']:+.2f} %). "
        f"Le gain reste toutefois modeste sur les seules variables spatiales pré-ouverture (n = {mod['n_observations']}), "
        "avec un R² négatif. Le gain de Huber par ville est estimé à 0,041 point. L’intervalle bootstrap à 95 % va de −0,054 à +0,138 point et inclut zéro.",
        title="Le gain reste incertain",
        icon=":material/science:",
    )
else:
    st.warning(
        f"Sur les seules variables géographiques pré-ouverture (n = {mod['n_observations']}), aucun modèle ne bat nettement "
        f"la baseline Naïf (Médiane) en MAE ({mod['mae_naif_mediane_cv5']:.3f} vs {mod['mae_meilleur_cv5']:.3f} points). "
        "Cela démontre honnêtement que la satisfaction client dépend surtout de facteurs internes non observés avant ouverture "
        "(qualité des plats, prix, service), absents sans données TripAdvisor/menus.",
        title="Constat scientifique important",
        icon=":material/science:",
    )

with st.container(border=True):
    st.subheader("Comparaison des MAE (KFold 5 plis vs GroupKFold par ville)")
    comp_chart = comp.sort_values("MAE_CV5").copy()
    mae_ref = float(mod["mae_naif_mediane_cv5"])
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": comp_chart[["Modele", "MAE_CV5", "MAE_GroupKFold"]]},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
            "yAxis": {"type": "value", "name": "MAE (points %)"},
            "series": [
                {
                    "type": "bar",
                    "name": "KFold 5 plis",
                    "encode": {"x": "Modele", "y": "MAE_CV5"},
                    "markLine": {"data": [{"yAxis": mae_ref, "name": "Naïf Médiane"}]},
                },
                {
                    "type": "bar",
                    "name": "GroupKFold (par ville)",
                    "encode": {"x": "Modele", "y": "MAE_GroupKFold"},
                },
            ],
        },
        height=360,
        alt="Comparaison des erreurs MAE en validation croisée 5-fold et par ville entre 4 modèles ML et 2 baselines naïves",
    )

with st.container(border=True):
    st.subheader("Tableau complet des métriques de validation croisée")
    st.dataframe(
        comp,
        hide_index=True,
        column_config={
            "MAE_CV5": st.column_config.NumberColumn("MAE CV5", format="%.3f"),
            "MAE_CV5_std": st.column_config.NumberColumn("Écart-type CV5", format="%.3f"),
            "RMSE_CV5": st.column_config.NumberColumn("RMSE CV5", format="%.3f"),
            "R2_CV5": st.column_config.NumberColumn("R² CV5", format="%.4f"),
            "MAE_GroupKFold": st.column_config.NumberColumn("MAE GroupCV", format="%.3f"),
            "RMSE_GroupKFold": st.column_config.NumberColumn("RMSE GroupCV", format="%.3f"),
            "R2_GroupKFold": st.column_config.NumberColumn("R² GroupCV", format="%.4f"),
        },
        alt="Tableau comparatif complet des métriques MAE, RMSE et R2 en validation croisée 5-fold et GroupKFold",
    )

st.subheader(f"Interprétabilité SHAP ({mod['modele_shap']}) et analyse des résidus")
col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True, height="stretch"):
        st.image(
            str(utils.FIGURES_DIR / "09_shap_importance.png"),
            caption="Importance moyenne absolue des valeurs SHAP (Top 15).",
            width="stretch",
            alt="Graphique en barres des 15 variables les plus influentes selon les valeurs SHAP absolues moyennes",
        )
with col_b:
    with st.container(border=True, height="stretch"):
        st.image(
            str(utils.FIGURES_DIR / "10_shap_beeswarm.png"),
            caption="Direction de l'effet des variables sur la note prédite.",
            width="stretch",
            alt="Graphique beeswarm SHAP montrant l'impact positif ou négatif de chaque variable sur la prédiction de note_pct",
        )

with st.container(border=True):
    st.image(
        str(utils.FIGURES_DIR / "08_predictions_vs_reel.png"),
        caption="Prédictions hors-pli du meilleur modèle ML vs notes réelles Glovo.",
        width="stretch",
        alt="Nuage de points des prédictions hors-pli contre les valeurs réelles et histogramme des résidus",
    )
