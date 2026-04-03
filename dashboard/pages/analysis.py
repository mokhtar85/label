import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


CORRELATION_VARS = [
    "score_final",
    "total_produits",
    "population",
    "nombre_parcs",
    "nombre_associations",
    "nombre_etab_sociaux",
    "surface_verte",
]


def _get_commune_hover_column(df: pd.DataFrame) -> str:
    if "commune_x" in df.columns:
        return "commune_x"
    if "commune" in df.columns:
        return "commune"
    return df.columns[0]


def _existing_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in df.columns]


def render_analysis_page(df_view: pd.DataFrame, load_geojson_func=None) -> None:
    del load_geojson_func

    st.title("📊 Dataviz & Analyse")
    st.markdown(
        """
        Cette page met en évidence les relations entre les ressources d'une commune,
        son tissu associatif, ses espaces verts et le score final obtenu au label.
        """
    )

    if df_view.empty:
        st.warning("Aucune donnée ne correspond aux filtres sélectionnés.")
        return

    df_plot = df_view.copy()
    df_plot["score_plot"] = pd.to_numeric(df_plot.get("score_final"), errors="coerce").fillna(0)
    df_plot["score_final"] = df_plot["score_plot"]

    for column in ["score_plot", "total_produits", "population", "nombre_parcs", "nombre_associations", "nombre_etab_sociaux", "surface_verte"]:
        if column in df_plot.columns:
            df_plot[column] = pd.to_numeric(df_plot[column], errors="coerce")

    hover_col = _get_commune_hover_column(df_plot)

    st.info(
        "Commencez par la corrélation globale pour identifier les variables les plus liées au score final, "
        "puis descendez vers les distributions et le nuage de points pour lire les écarts entre communes."
    )

    st.subheader("1. Corrélations avec le score final")
    corr_matrix = None
    corr_vars = _existing_columns(df_plot, CORRELATION_VARS)
    if len(corr_vars) < 2:
        st.warning("Impossible de calculer les corrélations avec les colonnes disponibles.")
    else:
        corr_df = df_plot.dropna(subset=corr_vars).copy()
        if corr_df.empty:
            st.warning("Impossible de calculer les corrélations avec les colonnes disponibles.")
        else:
            corr_matrix = corr_df[corr_vars].corr(numeric_only=True).round(2)

    if corr_matrix is not None:
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=corr_matrix.values,
                texttemplate="%{text:.2f}",
                hovertemplate="%{y} × %{x}<br>Corrélation: %{z:.2f}<extra></extra>",
                colorbar=dict(title="r"),
            )
        )
        fig_corr.update_layout(
            template="plotly_white",
            title="Matrice de corrélation des variables clés",
            xaxis_title="Variables",
            yaxis_title="Variables",
            height=640,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        if "score_final" in corr_matrix.columns:
            corr_score = (
                corr_matrix["score_final"]
                .drop(labels=["score_final"], errors="ignore")
                .sort_values(ascending=False)
                .reset_index()
            )
            corr_score.columns = ["variable", "correlation"]

            positive_corr = corr_score[corr_score["correlation"] > 0]
            if positive_corr.empty:
                st.info("Aucune variable ne ressort avec une corrélation positive nette sur ce sous-ensemble filtré.")
            else:
                top_variable = positive_corr.iloc[0]
                st.markdown(
                    f"**Lecture rapide :** la variable la plus positivement corrélée au score final est `{top_variable['variable']}` "
                    f"avec une corrélation de **{top_variable['correlation']:.2f}** sur les données filtrées."
                )

    st.info(
        "Le tissu associatif et les structures sociales sont ici comparés par médiane pour limiter l'effet des valeurs extrêmes."
    )

    st.subheader("2. Tissu associatif et social selon le score")
    assoc_df = None
    assoc_cols = _existing_columns(df_plot, ["score_plot", "nombre_associations", "nombre_etab_sociaux"])
    if len(assoc_cols) < 2:
        st.warning("Les colonnes nécessaires au graphique associatif ne sont pas toutes présentes dans le jeu de données chargé.")
    else:
        assoc_df = df_plot.dropna(subset=assoc_cols).copy()
    if assoc_df is None or assoc_df.empty:
        st.warning("Aucune donnée exploitable pour comparer les associations et les établissements sociaux.")
    else:
        assoc_summary = (
            assoc_df.groupby("score_plot", as_index=False)[["nombre_associations", "nombre_etab_sociaux"]]
            .median()
            .sort_values("score_plot")
        )

        fig_assoc = go.Figure()
        fig_assoc.add_trace(
            go.Bar(
                name="Médiane associations",
                x=assoc_summary["score_plot"],
                y=assoc_summary["nombre_associations"],
                marker_color="#2f855a",
            )
        )
        fig_assoc.add_trace(
            go.Bar(
                name="Médiane établissements sociaux",
                x=assoc_summary["score_plot"],
                y=assoc_summary["nombre_etab_sociaux"],
                marker_color="#63b3ed",
            )
        )
        fig_assoc.update_layout(
            template="plotly_white",
            title="Médiane du tissu associatif et social par score final",
            xaxis_title="Score final",
            yaxis_title="Valeur médiane",
            barmode="group",
        )
        fig_assoc.update_xaxes(type="category")
        st.plotly_chart(fig_assoc, use_container_width=True)

    st.markdown(
        """
        **Interprétation attendue :** si les communes à 3 pattes se distinguent nettement ici,
        cela peut indiquer qu'un écosystème local plus dense facilite la mise en place d'actions en faveur des animaux.
        """
    )

    st.subheader("3. Nature et score final")
    nature_df = None
    nature_source = "surface_verte" if "surface_verte" in df_plot.columns else "nombre_parcs"
    nature_cols = _existing_columns(df_plot, ["score_plot", nature_source])
    if len(nature_cols) < 2:
        st.warning("Les colonnes nécessaires à l'analyse de la nature ne sont pas toutes présentes dans le jeu de données chargé.")
    else:
        nature_df = df_plot.dropna(subset=nature_cols).copy()
    if nature_df is None or nature_df.empty:
        st.warning("Aucune donnée exploitable pour analyser la nature selon le score final.")
    else:
        fig_nature = px.box(
            nature_df,
            x="score_plot",
            y=nature_source,
            points="outliers",
            log_y=True,
            title=(
                "Distribution de la surface verte par score final"
                if nature_source == "surface_verte"
                else "Distribution du nombre de parcs par score final"
            ),
            labels={
                "score_plot": "Score final",
                nature_source: "Surface verte (ha)" if nature_source == "surface_verte" else "Nombre de parcs",
            },
        )
        fig_nature.update_layout(template="plotly_white", showlegend=False)
        fig_nature.update_xaxes(type="category")
        st.plotly_chart(fig_nature, use_container_width=True)

    st.info(
        "La dernière vue croise richesse et nature afin de repérer les communes qui combinent des ressources financières élevées et un patrimoine vert important."
    )

    st.subheader("4. Richesse, nature et taille de population")
    scatter_df = None
    scatter_cols = _existing_columns(df_plot, ["total_produits", "surface_verte", "population", "score_plot"])
    if len(scatter_cols) < 4:
        st.warning("Les colonnes nécessaires au nuage de points global ne sont pas toutes présentes dans le jeu de données chargé.")
    else:
        scatter_df = df_plot.dropna(subset=scatter_cols).copy()
    if scatter_df is None or scatter_df.empty:
        st.warning("Aucune donnée exploitable pour construire le nuage de points global.")
    else:
        population_max = scatter_df["population"].max()
        size_ref = max(population_max / 40, 1) if pd.notna(population_max) and population_max > 0 else 1

        fig_scatter = px.scatter(
            scatter_df,
            x="total_produits",
            y="surface_verte",
            color="score_plot",
            size="population",
            size_max=38,
            color_continuous_scale="Viridis",
            hover_name=hover_col,
            hover_data={
                "score_plot": True,
                "population": ":,.0f",
                "total_produits": ":,.0f",
                "surface_verte": ":,.2f",
                hover_col: False,
            },
            labels={
                "total_produits": "Richesse / total produits",
                "surface_verte": "Nature / surface verte (ha)",
                "score_plot": "Score final",
                "population": "Population",
            },
            title="Richesse et nature des communes, pondérées par la population",
            template="plotly_white",
        )
        fig_scatter.update_traces(marker=dict(opacity=0.78, line=dict(width=0.4, color="rgba(40,40,40,0.5)")))
        fig_scatter.update_layout(coloraxis_colorbar=dict(title="Score final"))
        fig_scatter.update_traces(marker_sizeref=size_ref)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown(
        """
        **Piste de lecture :** les points en haut à droite représentent des communes potentiellement favorisées,
        mais l'échelle de couleur permet de vérifier si cette combinaison s'accompagne réellement d'un meilleur score final.
        """
    )

    csv_data = df_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Télécharger les données filtrées (CSV)",
        data=csv_data,
        file_name="communes_filtrees.csv",
        mime="text/csv",
    )
