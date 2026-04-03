import streamlit as st

from dashboard.config import setup_page
from dashboard.constants import MENU_OPTIONS
from dashboard.data import load_data, load_geojson, prepare_data
from dashboard.ml import SKLEARN_IMPORT_ERROR, train_label_model
from dashboard.pages.analysis import render_analysis_page
from dashboard.pages.home import render_home_page
from dashboard.pages.simulator import render_simulator_page
from dashboard.ui import render_sidebar


def main() -> None:
    setup_page()

    df_final = prepare_data(load_data())
    ml_model, ml_metrics = train_label_model(df_final)

    menu, df_view = render_sidebar(df_final)

    if menu == MENU_OPTIONS[0]:
        render_home_page(df_view)
    elif menu == MENU_OPTIONS[1]:
        render_analysis_page(df_view, load_geojson)
    elif menu == MENU_OPTIONS[2]:
        render_simulator_page(df_final, ml_model, ml_metrics, SKLEARN_IMPORT_ERROR)
    else:
        st.error("Menu inconnu")


if __name__ == "__main__":
    main()
