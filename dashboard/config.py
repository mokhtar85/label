import streamlit as st


def setup_page() -> None:
    st.set_page_config(
        page_title="Ville Amie des Animaux - Dashboard",
        page_icon="🐾",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .main {
            background: linear-gradient(180deg, #f8fbf8 0%, #eef5ef 100%);
        }
        .block-container {
            padding-top: 1.4rem;
        }
        .card {
            border-radius: 14px;
            padding: 0.9rem 1rem;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.28);
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.25);
        }
        .card h4,
        .card p {
            color: #e5e7eb !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
