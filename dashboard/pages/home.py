import pandas as pd
import streamlit as st


def render_home_page(df_view: pd.DataFrame) -> None:
    st.title("Ville Amie des Animaux : Décryptage & Simulation 🐶🐱")
    st.markdown(
        """
        <div class='card'>
            <h4 style='margin-bottom:0.4rem;'>La problématique</h4>
            <p style='margin-top:0;'>Au-delà des discours politiques, quels facteurs mesurables (budget, espaces verts, dynamique financière) expliquent vraiment l'obtention d'un label favorable aux animaux ?</p>
            <h4 style='margin-bottom:0.4rem;'>La mission</h4>
            <p style='margin-top:0;'>Fournir une lecture claire et interactive de l'Open Data pour comparer les communes et simuler un niveau de label potentiel.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    nb_villes = df_view["commune"].nunique()
    budget_median = df_view["total_produits"].median()
    surface_median = df_view["surface_verte"].median()
    part_3 = (df_view["score_int"] == 3).mean() * 100

    kpi1.metric("Communes analysées", f"{nb_villes:,}".replace(",", " "))
    kpi2.metric("Budget médian", f"{budget_median:,.0f} k€".replace(",", " ") if pd.notna(budget_median) else "N/A")
    kpi3.metric("Surface verte médiane", f"{surface_median:,.0f} m²".replace(",", " ") if pd.notna(surface_median) else "N/A")
    kpi4.metric("Part des 3 Pattes", f"{part_3:.1f}%" if pd.notna(part_3) else "N/A")

    st.success("Utilisez les filtres dans la barre latérale pour personnaliser toute l'analyse.")
