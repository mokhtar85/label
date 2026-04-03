import sys

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.constants import SCORE_LABEL_MAP


def _heuristic_prediction(
    budget_par_h: float,
    surface_par_h: float,
    veterinaires: int,
    ref_budget: dict,
    ref_surface: dict,
):
    score = 0
    if budget_par_h >= ref_budget.get(0.75, 0):
        score += 2
    elif budget_par_h >= ref_budget.get(0.5, 0):
        score += 1

    if surface_par_h >= ref_surface.get(0.75, 0):
        score += 2
    elif surface_par_h >= ref_surface.get(0.5, 0):
        score += 1

    if veterinaires >= 8:
        score += 1

    if score <= 1:
        return "Encouragement", None, None
    if score == 2:
        return "1 Patte", None, None
    if score == 3:
        return "2 Pattes", None, None
    return "3 Pattes", None, None


def _ml_prediction(ml_model, budget: float, population: int, espaces_verts: float, nombre_parcs: int):
    input_df = pd.DataFrame(
        {
            "total_produits": [float(budget)],
            "population": [float(population)],
            "surface_verte": [float(espaces_verts)],
            "nombre_parcs": [float(nombre_parcs)],
            "excedent_brut": [float(budget * 0.12)],
        }
    )

    pred_class = int(ml_model.predict(input_df)[0])
    proba = ml_model.predict_proba(input_df)[0]
    classes = ml_model.named_steps["model"].classes_
    proba_df = pd.DataFrame(
        {
            "Niveau": [SCORE_LABEL_MAP.get(int(c), f"Classe {int(c)}") for c in classes],
            "Probabilité": proba,
        }
    )

    label_pred = SCORE_LABEL_MAP.get(pred_class, str(pred_class))
    confidence = float(proba.max()) * 100
    return label_pred, confidence, proba_df


def render_simulator_page(df_final: pd.DataFrame, ml_model, ml_metrics: dict, sklearn_import_error: str) -> None:
    st.title("Simulateur de Label 🐾")
    st.markdown("Entrez les caractéristiques de votre ville pour estimer un niveau de label et obtenir des pistes d'amélioration.")

    if ml_model is not None:
        quality_info = f"Modèle entraîné sur {ml_metrics.get('n_samples', 0)} lignes"
        if "accuracy" in ml_metrics:
            quality_info += f" | Accuracy holdout: {ml_metrics['accuracy']:.2f}"
        st.success(quality_info)
    else:
        st.warning("Mode heuristique: modèle ML indisponible (ou données insuffisantes).")
        st.caption(f"Python actif: {sys.executable}")
        if sklearn_import_error:
            st.caption(f"Détail import ML: {sklearn_import_error}")

    with st.form("form_simulateur"):
        col1, col2 = st.columns(2)

        with col1:
            budget = st.slider("Budget total de la commune (k€)", min_value=1000, max_value=300000, value=20000, step=500)
            population = st.number_input("Population (Habitants)", min_value=100, value=15000)
            espaces_verts = st.number_input("Surface d'espaces verts (m²)", min_value=0.0, value=250000.0)

        with col2:
            _politique = st.selectbox("Couleur politique", ["Gauche", "Droite", "Centre", "Autre"])
            veterinaires = st.number_input("Nombre de vétérinaires", min_value=0, value=2)
            nombre_parcs = st.number_input("Nombre de parcs", min_value=0, value=12)

        submit = st.form_submit_button("🚀 Lancer l'algorithme")

    if not submit:
        return

    st.divider()
    st.subheader("Résultat de l'estimation")

    budget_par_h = (budget * 1000) / population if population > 0 else 0
    surface_par_h = espaces_verts / population if population > 0 else 0

    ref_budget = df_final["budget_par_habitant"].quantile([0.25, 0.5, 0.75]).to_dict()
    ref_surface = df_final["surface_verte_par_habitant"].quantile([0.25, 0.5, 0.75]).to_dict()

    if ml_model is not None:
        label_pred, confidence, proba_df = _ml_prediction(
            ml_model,
            budget,
            population,
            espaces_verts,
            nombre_parcs,
        )
    else:
        label_pred, confidence, proba_df = _heuristic_prediction(
            budget_par_h,
            surface_par_h,
            int(veterinaires),
            ref_budget,
            ref_surface,
        )

    st.success(f"Prédiction estimée : {label_pred}")
    if confidence is not None:
        st.write(f"Confiance du modèle : {confidence:.1f}%")
    st.write(f"Budget par habitant estimé : {budget_par_h:,.1f} €".replace(",", " "))
    st.write(f"Surface verte par habitant : {surface_par_h:,.2f} m²".replace(",", " "))

    if proba_df is not None:
        fig_proba = px.bar(
            proba_df,
            x="Niveau",
            y="Probabilité",
            color="Niveau",
            color_discrete_sequence=["#97a97c", "#6c8f5f", "#4f772d", "#31572c"],
            title="Probabilité par classe prédite",
        )
        fig_proba.update_layout(showlegend=False, yaxis_tickformat=".0%")
        st.plotly_chart(fig_proba, use_container_width=True)

    tips = []
    if budget_par_h < ref_budget.get(0.5, 0):
        tips.append("Augmenter le budget local dédié aux services et infrastructures utiles au bien-être animal.")
    if surface_par_h < ref_surface.get(0.5, 0):
        tips.append("Renforcer les espaces verts accessibles (parcs, coulées vertes, zones de promenade).")
    if veterinaires < 4:
        tips.append("Soutenir l'offre vétérinaire locale via partenariats ou facilitation d'installation.")

    if tips:
        st.info("Pistes prioritaires d'amélioration")
        for tip in tips:
            st.write(f"- {tip}")
    else:
        st.info("Votre profil simulé est déjà compétitif sur les principaux indicateurs disponibles.")

    st.caption("Le simulateur utilise un modèle Random Forest entraîné sur les données disponibles. En cas d'indisponibilité, un mode heuristique prend le relais.")
    st.caption("Note: la variable politique est conservée pour l'UX mais n'est pas utilisée par le modèle car absente du dataset d'entraînement.")
