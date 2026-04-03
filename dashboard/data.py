import json
from urllib.request import urlopen

import pandas as pd
import streamlit as st

from dashboard.constants import SCORE_LABEL_MAP


@st.cache_data
def load_data(path: str = "dataset_complet_vf.csv") -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    numeric_cols = [
        "score_final",
        "population",
        "total_produits",
        "charges_total",
        "resultat_comptable",
        "excedent_brut",
        "surface_verte",
        "nombre_parcs",
        "code_departement",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "commune_x" in df.columns:
        df["commune"] = df["commune_x"].fillna("Inconnue").str.title()
    elif "commune_y" in df.columns:
        df["commune"] = df["commune_y"].fillna("Inconnue").str.title()
    else:
        df["commune"] = "Inconnue"

    df["score_int"] = pd.to_numeric(df.get("score_final"), errors="coerce").astype("Int64")
    df["niveau_label"] = df["score_int"].map(SCORE_LABEL_MAP).fillna("Non classé")

    if {"total_produits", "population"}.issubset(df.columns):
        df["budget_par_habitant"] = (df["total_produits"] * 1000) / df["population"]
    else:
        df["budget_par_habitant"] = pd.NA

    if {"surface_verte", "population"}.issubset(df.columns):
        df["surface_verte_par_habitant"] = df["surface_verte"] / df["population"]
    else:
        df["surface_verte_par_habitant"] = pd.NA

    if "code_departement" in df.columns:
        df["code_departement_str"] = (
            pd.to_numeric(df["code_departement"], errors="coerce")
            .astype("Int64")
            .astype(str)
            .str.replace("<NA>", "", regex=False)
            .str.zfill(2)
        )
    else:
        df["code_departement_str"] = ""

    if "code_commune" in df.columns:
        df["code_commune_str"] = (
            pd.to_numeric(df["code_commune"], errors="coerce")
            .astype("Int64")
            .astype(str)
            .str.replace("<NA>", "", regex=False)
            .str.zfill(5)
        )
    else:
        df["code_commune_str"] = ""

    return df


@st.cache_data
def load_geojson(url: str) -> dict:
    with urlopen(url) as response:
        return json.load(response)


def apply_global_filters(
    df: pd.DataFrame,
    selected_deps: list[int],
    selected_scores: list[str],
    selected_pop: tuple[int, int],
) -> pd.DataFrame:
    df_view = df.copy()
    if selected_deps:
        df_view = df_view[df_view["code_departement"].isin(selected_deps)]
    if selected_scores:
        df_view = df_view[df_view["niveau_label"].isin(selected_scores)]

    return df_view[
        df_view["population"].between(selected_pop[0], selected_pop[1], inclusive="both")
        | df_view["population"].isna()
    ]
