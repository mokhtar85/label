import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ajouter le projet root au chemin Python
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src"))

from core.data_processor import get_project_root


FIGURES = os.path.join(get_project_root(), "reports", "figures")
os.makedirs(FIGURES, exist_ok=True)


def save_figure(filename, title=""):
    """Sauvegarder et fermer la figure."""
    plt.tight_layout()
    filepath = os.path.join(FIGURES, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ {title or filename}")


def plot_boxplot_with_stats(df, col_x, col_y, title, xlabel, ylabel, filename, currency=False):
    """Boxplot générique avec statistiques annotées, points individuels et couleurs."""
    df_clean = df.dropna(subset=[col_x, col_y])
    if df_clean.empty:
        print(f"⚠️  Pas de données pour {filename}")
        return
    
    stats = df_clean.groupby(col_x)[col_y].agg(
        count="count", mean="mean", median="median",
        q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75),
        min="min", max="max"
    ).reset_index()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Boxplot coloré
    sns.boxplot(data=df_clean, x=col_x, y=col_y, showfliers=True, ax=ax, 
               palette="Set2", width=0.6)
    
    # Ajouter les points individuels
    sns.stripplot(data=df_clean, x=col_x, y=col_y, 
                 color="black", alpha=0.3, size=4, ax=ax)
    
    ax.set_title(title, fontsize=12, weight='bold')
    ax.set_xlabel(xlabel, fontsize=11, weight='bold')
    ax.set_ylabel(ylabel, fontsize=11, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Ajouter les statistiques annotées
    for i, row in stats.iterrows():
        suffix = "€" if currency else ""
        text = f"n={int(row['count'])}\nMed={row['median']:,.0f}{suffix}"
        ax.text(i, ax.get_ylim()[1] * 0.95, text, ha='center', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    save_figure(filename, title)


def plot_population_by_score(df):
    """Population selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "population",
        "Population selon le niveau du label",
        "Score du label (0 à 3)", "Population",
        "01_population_by_score.png"
    )


def plot_budget_by_score(df):
    """Budget municipal selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "total_produits",
        "Budget municipal selon le niveau du label",
        "Score du label", "Total des produits (€)",
        "02_budget_by_score.png",
        currency=True
    )


def plot_excedent_by_score(df):
    """Marge financière (excédent brut) selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "excedent_brut",
        "Marge financière selon le score du label",
        "Score du label", "Excédent brut (€)",
        "03_excedent_by_score.png",
        currency=True
    )


def plot_surface_verte_by_score(df):
    """Surface verte selon le score du label (sans valeurs extrêmes)."""
    df_clean = df.dropna(subset=["score_final", "surface_verte"]).copy()
    
    # Suppression des valeurs extrêmes via IQR
    Q1 = df_clean["surface_verte"].quantile(0.25)
    Q3 = df_clean["surface_verte"].quantile(0.75)
    IQR = Q3 - Q1
    df_clean = df_clean[df_clean["surface_verte"] <= Q3 + 1.5 * IQR]

    plot_boxplot_with_stats(
        df_clean, "score_final", "surface_verte",
        "Surface verte selon le niveau du label (sans valeurs extrêmes)",
        "Score du label", "Surface verte (m²)",
        "07_surface_verte_by_score.png"
    )


def plot_nombre_parcs_by_score(df):
    """Nombre de parcs selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "nombre_parcs",
        "Nombre de parcs selon le niveau du label",
        "Score du label", "Nombre de parcs",
        "08_nombre_parcs_by_score.png"
    )


def plot_nombre_etab_sociaux_by_score(df):
    """Établissements sociaux selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "nombre_etab_sociaux",
        "Établissements sociaux selon le niveau du label",
        "Score du label", "Nombre d'établissements sociaux",
        "09_nombre_etab_sociaux_by_score.png"
    )


def plot_nombre_associations_by_score(df):
    """Nombre d'associations selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "nombre_associations",
        "Associations selon le niveau du label",
        "Score du label", "Nombre d'associations",
        "10_nombre_associations_by_score.png"
    )


def plot_nombre_veterinaires_by_score(df):
    """Nombre de vétérinaires selon le score du label."""
    plot_boxplot_with_stats(
        df, "score_final", "nombre_veterinaires",
        "Vétérinaires selon le niveau du label",
        "Score du label", "Nombre de vétérinaires",
        "11_nombre_veterinaires_by_score.png"
    )


def compute_score_financier(df):
    """Calcule le score financier normalisé."""
    cols_finance = ["total_produits", "excedent_brut", "caf_nette", "fonds_roulement", "dette_encours"]
    cols_finance = [col for col in cols_finance if col in df.columns]
    
    df_fin = df.copy()
    
    def zscore(s):
        mean, std = s.mean(), s.std()
        return (s - mean) / std if std > 0 else s - mean
    
    for col in cols_finance:
        df_fin[f"z_{col}"] = -zscore(df_fin[col]) if "dette" in col.lower() else zscore(df_fin[col])
    
    df_fin["score_financier"] = df_fin[[f"z_{col}" for col in cols_finance]].mean(axis=1, skipna=True)
    return df_fin


def plot_financial_score_vs_label(df):
    """Score financier par score final du label (boxplot pour meilleure lisibilité)."""
    # Calculer le score financier
    df = compute_score_financier(df)
    
    # Plot : Boxplot du score financier par score final
    df_plot = df.dropna(subset=["score_final", "score_financier"])
    if df_plot.empty:
        print("⚠️  Pas de données pour le score financier vs label")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Boxplot coloré par score final
    bp = sns.boxplot(data=df_plot, x="score_final", y="score_financier", 
                     palette="Set2", ax=ax, width=0.6)
    
    # Ajouter les points individuels en semi-transparent
    sns.stripplot(data=df_plot, x="score_final", y="score_financier", 
                 color="black", alpha=0.3, size=4, ax=ax)
    
    ax.set_xlabel("Score final du label", fontsize=11, weight='bold')
    ax.set_ylabel("Score financier (normalisé)", fontsize=11, weight='bold')
    ax.set_title("Santé financière des communes par score de label", fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Ajouter les statistiques
    stats = df_plot.groupby("score_final")["score_financier"].agg(["median", "mean", "count"])
    for i, (score, row) in enumerate(stats.iterrows()):
        text = f"n={int(row['count'])}\nMed={row['median']:.2f}"
        ax.text(i, ax.get_ylim()[1] * 0.95, text, ha='center', fontsize=9, 
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    save_figure("04_financial_score_vs_label.png", "Santé financière par label")


def plot_population_medians(df):
    """Figure avec seulement les médianes de population par score du label."""
    # Préparation des données
    df_plot = df.dropna(subset=["score_final", "population"]).copy()
    df_plot["score_final"] = df_plot["score_final"].astype(int)
    
    df_medians = df_plot.groupby("score_final")["population"].median().reset_index()
    
    dict_labels = {0: "Encouragement", 1: "1 Patte", 2: "2 Pattes", 3: "3 Pattes"}
    df_medians["Niveau"] = df_medians["score_final"].map(dict_labels)
    
    # Création de la figure avec matplotlib
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(df_medians["Niveau"], df_medians["population"], 
                   color='#5D9CEC', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}',
                ha='center', va='bottom', fontsize=10, weight='bold')
    
    ax.set_xlabel("Niveau du label", fontsize=11, weight='bold')
    ax.set_ylabel("Population médiane (habitants)", fontsize=11, weight='bold')
    ax.set_title("Population médiane selon le niveau du label", fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    save_figure("05_population_medians.png", "Population médiane")


def plot_finance_medians(df):
    """Figure avec seulement les médianes de finance par score du label."""
    # Préparation des données
    df_plot = df.dropna(subset=["score_final", "total_produits", "excedent_brut"]).copy()
    df_plot["score_final"] = df_plot["score_final"].astype(int)
    
    df_medians = df_plot.groupby("score_final")[["total_produits", "excedent_brut"]].median().reset_index()
    
    dict_labels = {0: "Encouragement", 1: "1 Patte", 2: "2 Pattes", 3: "3 Pattes"}
    df_medians["Niveau"] = df_medians["score_final"].map(dict_labels)
    
    # Création de la figure avec matplotlib
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df_medians))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, df_medians["total_produits"], width,
                   label="Budget total", color='#5D9CEC', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, df_medians["excedent_brut"], width,
                   label="Excédent brut", color='#F39C12', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Ajouter les valeurs sur les barres
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}',
                ha='center', va='bottom', fontsize=9, weight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}',
                ha='center', va='bottom', fontsize=9, weight='bold')
    
    ax.set_xlabel("Niveau du label", fontsize=11, weight='bold')
    ax.set_ylabel("Finance médiane (€)", fontsize=11, weight='bold')
    ax.set_title("Budget et Excédent brut médians selon le niveau du label", fontsize=12, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_medians["Niveau"])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    save_figure("06_financial_medians.png", "Finance médiane")


def plot_surface_verte_medians(df):
    """Médianes de surface verte par score du label."""
    df_plot = df.dropna(subset=["score_final", "surface_verte"]).copy()
    df_plot["score_final"] = df_plot["score_final"].astype(int)
    df_medians = df_plot.groupby("score_final")["surface_verte"].median().reset_index()
    dict_labels = {0: "Encouragement", 1: "1 Patte", 2: "2 Pattes", 3: "3 Pattes"}
    df_medians["Niveau"] = df_medians["score_final"].map(dict_labels)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(df_medians["Niveau"], df_medians["surface_verte"],
                  color='#5D9CEC', alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.2f}', ha='center', va='bottom', fontsize=10, weight='bold')
    ax.set_xlabel("Niveau du label", fontsize=11, weight='bold')
    ax.set_ylabel("Surface verte médiane (m²)", fontsize=11, weight='bold')
    ax.set_title("Surface verte médiane selon le niveau du label", fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    save_figure("12_surface_verte_medians.png", "Surface verte médiane")


def plot_infra_medians(df):
    """Médianes de parcs et établissements sociaux par score du label."""
    df_plot = df.dropna(subset=["score_final", "nombre_parcs", "nombre_etab_sociaux"]).copy()
    df_plot["score_final"] = df_plot["score_final"].astype(int)
    df_medians = df_plot.groupby("score_final")[["nombre_parcs", "nombre_etab_sociaux"]].median().reset_index()
    dict_labels = {0: "Encouragement", 1: "1 Patte", 2: "2 Pattes", 3: "3 Pattes"}
    df_medians["Niveau"] = df_medians["score_final"].map(dict_labels)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_medians))
    width = 0.35
    bars1 = ax.bar(x - width/2, df_medians["nombre_parcs"], width,
                   label="Parcs", color='#2ECC71', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, df_medians["nombre_etab_sociaux"], width,
                   label="Étab. sociaux", color='#9B59B6', alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=9, weight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=9, weight='bold')
    ax.set_xlabel("Niveau du label", fontsize=11, weight='bold')
    ax.set_ylabel("Médiane", fontsize=11, weight='bold')
    ax.set_title("Parcs et établissements sociaux médians selon le niveau du label", fontsize=12, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_medians["Niveau"])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    save_figure("13_infra_medians.png", "Parcs et étab. sociaux médians")


def plot_social_medians(df):
    """Médianes d'associations et vétérinaires par score du label."""
    df_plot = df.dropna(subset=["score_final", "nombre_associations", "nombre_veterinaires"]).copy()
    df_plot["score_final"] = df_plot["score_final"].astype(int)
    df_medians = df_plot.groupby("score_final")[["nombre_associations", "nombre_veterinaires"]].median().reset_index()
    dict_labels = {0: "Encouragement", 1: "1 Patte", 2: "2 Pattes", 3: "3 Pattes"}
    df_medians["Niveau"] = df_medians["score_final"].map(dict_labels)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_medians))
    width = 0.35
    bars1 = ax.bar(x - width/2, df_medians["nombre_associations"], width,
                   label="Associations", color='#E74C3C', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, df_medians["nombre_veterinaires"], width,
                   label="Vétérinaires", color='#F39C12', alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=9, weight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=9, weight='bold')
    ax.set_xlabel("Niveau du label", fontsize=11, weight='bold')
    ax.set_ylabel("Médiane", fontsize=11, weight='bold')
    ax.set_title("Associations et vétérinaires médians selon le niveau du label", fontsize=12, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_medians["Niveau"])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    save_figure("14_social_medians.png", "Associations et vétérinaires médians")


def generate_all_figures(df):
    """Génère toutes les visualisations."""
    print("📊 Génération des visualisations...")
    print("=" * 60)
    
    df = df[df["score_final"] > 0].copy()

    # Boxplots avec détails
    plot_population_by_score(df)
    plot_budget_by_score(df)
    plot_excedent_by_score(df)
    plot_financial_score_vs_label(df)
    
    # Figure avec seulement les médianes de population
    plot_population_medians(df)
    
    # Figure combinée avec 3 médianes côte à côte
    plot_finance_medians(df)
    
    # Nouvelles variables
    plot_surface_verte_by_score(df)
    plot_nombre_parcs_by_score(df)
    plot_nombre_etab_sociaux_by_score(df)
    plot_nombre_associations_by_score(df)
    plot_nombre_veterinaires_by_score(df)

    plot_surface_verte_medians(df)
    plot_infra_medians(df)
    plot_social_medians(df)

    print("=" * 60)
    print(f"✅ Toutes les figures sauvegardées dans: {FIGURES}")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(get_project_root(), "data", "final", "dataset_complet_vf.csv"))
    generate_all_figures(df)

