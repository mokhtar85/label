import pandas as pd
import streamlit as st

from dashboard.constants import MENU_OPTIONS, SCORE_OPTIONS
from dashboard.data import apply_global_filters


def render_sidebar(df_final: pd.DataFrame):
    st.sidebar.title("🐾 Menu Principal")
    menu = st.sidebar.radio("Navigation :", MENU_OPTIONS)
    st.sidebar.markdown("---")

    st.sidebar.subheader("Filtres globaux")
    departements = sorted([int(d) for d in df_final["code_departement"].dropna().unique()])
    selected_deps = st.sidebar.multiselect(
        "Département(s)",
        options=departements,
        default=departements,
    )

    selected_scores = st.sidebar.multiselect(
        "Niveau de label",
        options=SCORE_OPTIONS,
        default=SCORE_OPTIONS,
    )

    pop_min = int(df_final["population"].dropna().min()) if df_final["population"].notna().any() else 0
    pop_max = int(df_final["population"].dropna().max()) if df_final["population"].notna().any() else 100000
    selected_pop = st.sidebar.slider(
        "Population",
        min_value=pop_min,
        max_value=pop_max,
        value=(pop_min, pop_max),
    )

    df_view = apply_global_filters(df_final, selected_deps, selected_scores, selected_pop)

    st.sidebar.markdown("---")
    st.sidebar.info(
        f"Projet Data - Édition 2026\\n\\nCommunes visibles : {len(df_view):,}".replace(",", " ")
    )

    return menu, df_view
