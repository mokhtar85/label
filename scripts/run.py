import os
import re
import sys
import pandas as pd

# Ajouter projet root et src au chemin Python
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src"))

from core.data_processor import get_project_root

# Chemins absolus
DATA_RAW = os.path.join(get_project_root(), "data", "brut")
DATA_PROCESSED = os.path.join(get_project_root(), "data", "processed")
DATA_FINAL = os.path.join(get_project_root(), "data", "final")

# Variables globales
idf_deps = ["75", "77", "78", "91", "92", "93", "94", "95"]


def fix_code(df):
    """Normalise code_commune: string, suppression des .0 et padding sur 5 caractères."""
    if df is None or "code_commune" not in df.columns:
        return df

    cleaned = (
        df["code_commune"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
        .str.extract(r"(\d+)", expand=False)
        .str.zfill(5)
    )

    df["code_commune"] = cleaned
    return df


def clean_text(value):
    """Nettoie une chaîne de caractères : trim, minuscules, espaces multiples."""
    if pd.isna(value):
        return None
    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value


def convertir_label(label):
    """Convertit le label texte en score numérique simple."""
    if pd.isna(label):
        return None

    label = str(label).strip().lower()

    if "3 patte" in label:
        return 3
    if "2 patte" in label:
        return 2
    if "1 patte" in label:
        return 1
    if "encouragement" in label:
        return 0

    return None


# Label dataset
def clean_label():
    df_label_brut = pd.read_csv(os.path.join(DATA_RAW, "label-ville-amie-des-animaux.csv"), sep=";", encoding="utf-8")

    colonnes_label = ["INSEE", "Commune", "Nombre final", "Edition 2020", "Edition 2022", "Edition 2024", "Mention 2020", "Mention 2022", "Mention 2024"]

    df_label = df_label_brut[colonnes_label].copy()

    df_label = df_label.rename(columns={
        "INSEE": "code_commune",
        "Commune": "commune",
        "Nombre final": "score_final",
        "Edition 2020": "edition_2020",
        "Edition 2022": "edition_2022",
        "Edition 2024": "edition_2024",
        "Mention 2020": "mention_2020",
        "Mention 2022": "mention_2022",
        "Mention 2024": "mention_2024"
    })

    df_label["commune"] = df_label["commune"].apply(clean_text)

    for col in ["edition_2020", "edition_2022", "edition_2024", "mention_2020", "mention_2022", "mention_2024"]:
        df_label[col] = df_label[col].apply(clean_text)
        df_label[col] = df_label[col].apply(convertir_label)
        df_label[col] = df_label[col].astype("Int64")

    df_label["edition_2022"] = df_label["edition_2022"].fillna(df_label["edition_2020"])
    df_label["edition_2024"] = df_label["edition_2024"].fillna(df_label["edition_2022"])

    df_label["mention_2022"] = df_label["mention_2022"].fillna(df_label["mention_2020"])
    df_label["mention_2024"] = df_label["mention_2024"].fillna(df_label["mention_2022"])

    df_label["edition_2020"] = df_label["edition_2020"].fillna(df_label["mention_2020"])
    df_label["edition_2022"] = df_label["edition_2022"].fillna(df_label["mention_2022"])
    df_label["edition_2024"] = df_label["edition_2024"].fillna(df_label["mention_2024"])

    df_label["edition_2022"] = df_label["edition_2022"].fillna(df_label["edition_2020"])
    df_label["edition_2024"] = df_label["edition_2024"].fillna(df_label["edition_2022"])

    df_label["score_final"] = df_label["score_final"].fillna(df_label["mention_2024"])

    df_label["score_final"] = df_label["score_final"].astype("Int64")

    df_label = df_label[["code_commune", "commune", "score_final", "edition_2020", "edition_2022", "edition_2024"]]

    df_label = df_label.dropna(subset=["code_commune", "commune"])
    df_label = df_label.drop_duplicates()
    df_label.to_csv(os.path.join(DATA_PROCESSED, "label_idf_clean.csv"), index=False, encoding="utf-8")
    return df_label


# Collectivites dataset
def clean_collectivites():
    df_collect_brut = pd.read_csv(os.path.join(DATA_RAW, "comptes-des-collectivites.csv"), sep=";", encoding="utf-8")
    df_collect_brut = df_collect_brut[df_collect_brut["Code Département"].isin(idf_deps)]

    colonnes_collect = ["Année", "Code Département", "Code Commune", "Population", "Total Produits", "Charges Total", "Résultat Comptable", "Excédent Brut", "Capacité d'autofinancement Nette du remboursement en capital des emprunts", "Fonds de Roulement", "Dette Encours total de la dette au 31 décembre N"]
    df_collect = df_collect_brut[colonnes_collect].copy()

    df_collect = df_collect.rename(columns={
        "Année": "annee_collectivites",
        "Code Département": "code_departement",
        "Code Commune": "code_commune",
        "Population": "population",
        "Total Produits": "total_produits",
        "Charges Total": "charges_total",
        "Résultat Comptable": "resultat_comptable",
        "Excédent Brut": "excedent_brut",
        "Capacité d'autofinancement Nette du remboursement en capital des emprunts": "caf_nette",
        "Fonds de Roulement": "fonds_roulement",
        "Dette Encours total de la dette au 31 décembre N": "dette_encours"
    })

    numeriques = ["annee_collectivites", "code_departement", "population", "total_produits", "charges_total", "resultat_comptable", "excedent_brut"]
    for col in numeriques:
        df_collect[col] = df_collect[col].astype("Int64")

    df_collect = df_collect.sort_values(["code_commune", "annee_collectivites"], ascending=[True, False])
    df_collect = df_collect.drop_duplicates(subset="code_commune", keep="first").reset_index(drop=True)

    df_collect = df_collect.dropna(subset=["annee_collectivites", "code_departement", "code_commune", "population", "total_produits"])
    df_collect = df_collect.drop_duplicates()
    df_collect.to_csv(os.path.join(DATA_PROCESSED, "collectivites_idf_clean.csv"), index=False, encoding="utf-8")
    return df_collect


# espace vert dataset
def clean_espaces_verts():
    df_nature_brut = pd.read_csv(os.path.join(DATA_RAW, "espaces-verts-et-boises-surfaciques-ouverts-ou-en-projets-douverture-au-public.csv"),
        sep=";",
        quoting=3,
        on_bad_lines='skip'
    )
    colonnes_nature = ["insee", "nom", "surfdonnee", "statouvlib"]

    df_nature = df_nature_brut[colonnes_nature].copy()

    df_nature = df_nature.rename(columns={
        "insee": "code_commune",
        "nom": "nom_parc",
        "surfdonnee": "surface_verte",
        "statouvlib": "statut_ouverture"
    })

    df_nature["nom_parc"] = df_nature["nom_parc"].apply(clean_text)
    df_nature["statut_ouverture"] = df_nature["statut_ouverture"].apply(clean_text)

    df_nature["code_commune"] = (
        df_nature["code_commune"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
        .str.extract(r"(\d+)", expand=False)
        .str.zfill(5)
    )

    df_nature["surface_verte"] = pd.to_numeric(df_nature["surface_verte"], errors='coerce').fillna(0)
    df_nature_agg = df_nature.groupby("code_commune", as_index=False).agg(
        surface_verte=("surface_verte", "sum"),
        nombre_parcs=("nom_parc", "count")
    )
    df_nature_agg.to_csv(os.path.join(DATA_PROCESSED, "espaces_verts_idf_clean.csv"), index=False, encoding="utf-8")
    return df_nature_agg


# Finess dataset
def clean_finess():
    df_finess = pd.read_csv(os.path.join(DATA_RAW, "finess.csv"), sep=";", encoding="utf-8", low_memory=False, on_bad_lines='skip')

    col_geo = "Code Commune"

    df_finess["Raison sociale"] = df_finess["Raison sociale"].fillna("").str.lower()
    mots_cibles = "ehpad|hôpital|hopital|clinique|ccas|centre social|retraite|handicap|hébergement"
    mots_exclus = "pharmacie|dentaire|optique|ambulance|laboratoire|imagerie|radiologie"

    df_filtre = df_finess[
        df_finess["Raison sociale"].str.contains(mots_cibles, regex=True) &
        ~df_finess["Raison sociale"].str.contains(mots_exclus, regex=True)
    ]

    df_finess_agg = df_filtre.groupby(col_geo, as_index=False).agg(
        nombre_etab_sociaux=("Numéro FINESS ET", "count")
    )
    df_finess_agg["nombre_etab_sociaux"] = df_finess_agg["nombre_etab_sociaux"].astype("Int64")

    df_finess_agg = df_finess_agg.rename(columns={col_geo: "code_commune"})
    df_finess_agg["code_commune"] = df_finess_agg["code_commune"].astype(str).str.split('.').str[0].str.zfill(5)

    df_finess_agg.to_csv(os.path.join(DATA_PROCESSED, "finess_idf_clean.csv"), index=False, encoding="utf-8")
    return df_finess_agg


# Associations dataset
def clean_associations():
    liste_dataframes = []

    for dep in idf_deps:
        fichier = f"rna_waldec_20260306_dpt_{dep}.csv"
        try:
            df_temp = pd.read_csv(os.path.join(DATA_RAW, fichier), sep=";", low_memory=False, encoding="utf-8")
            liste_dataframes.append(df_temp)
        except FileNotFoundError:
            pass

    df_rna = pd.concat(liste_dataframes, ignore_index=True)

    if "adrs_codeinsee" in df_rna.columns:
        col_geo = "adrs_codeinsee"
    else:
        col_geo = "adrs_codepostal"

    if "date_disso" in df_rna.columns:
        df_rna = df_rna[df_rna["date_disso"].isna() | df_rna["date_disso"].astype(str).str.contains("0001-01-01")]

    mots_cles = "animal|animaux|chien|chat|félin|canin|protection animale|refuge|stérilisation"

    df_rna["titre_propre"] = df_rna["titre"].fillna("").str.title()

    df_rna["titre_recherche"] = df_rna["titre"].fillna("").str.lower()
    if "objet" in df_rna.columns:
        df_rna["objet_recherche"] = df_rna["objet"].fillna("").str.lower()
    else:
        df_rna["objet_recherche"] = ""

    df_filtre_animaux = df_rna[
        df_rna["titre_recherche"].str.contains(mots_cles, regex=True, na=False) |
        df_rna["objet_recherche"].str.contains(mots_cles, regex=True, na=False)
    ]

    df_assos_agg = df_filtre_animaux.groupby(col_geo, as_index=False).agg(
        nombre_associations=("id", "count"),
        noms_associations=("titre_propre", lambda x: " | ".join(x))
    )
    df_assos_agg["nombre_associations"] = df_assos_agg["nombre_associations"].astype("Int64")

    df_assos_agg = df_assos_agg.rename(columns={col_geo: "code_commune"})
    df_assos_agg["code_commune"] = df_assos_agg["code_commune"].astype(str).str.split('.').str[0].str.zfill(5)
    df_assos_agg = df_assos_agg.drop(columns=["noms_associations"], errors='ignore')
    df_assos_agg.to_csv(os.path.join(DATA_PROCESSED, "associations_idf_clean.csv"), index=False, encoding="utf-8")
    return df_assos_agg


# annuaire-des-entreprises-etablissements-04_04_2026.csv
def clean_veterinaires():
    cols = ['siret', 'activitePrincipaleEtablissement', 'etatAdministratifEtablissement', 'libelleCommuneEtablissement', 'codeCommuneEtablissement', 'codePostalEtablissement']

    chunks = pd.read_csv(os.path.join(DATA_RAW, "annuaire-des-entreprises-etablissements-04_04_2026.csv"), usecols=cols, dtype=str, chunksize=100_000)

    result = []
    for chunk in chunks:
        filtered = chunk[
            (chunk['activitePrincipaleEtablissement'] == '75.00Z') &
            (chunk['etatAdministratifEtablissement'] == 'A') &
            (chunk['codeCommuneEtablissement'].str[:2].isin(idf_deps))
        ]
        result.append(filtered)

    if result:
        df_vetos = pd.concat(result)
        df_vetos["code_commune"] = df_vetos["codeCommuneEtablissement"].astype(str).str.split('.').str[0].str.zfill(5)
        
        count_par_commune = df_vetos.groupby("code_commune").size().reset_index(name='nombre_veterinaires')
        count_par_commune["nombre_veterinaires"] = count_par_commune["nombre_veterinaires"].astype("Int64")
        count_par_commune.to_csv(os.path.join(DATA_PROCESSED, "veterinaires_idf_clean.csv"), index=False, encoding="utf-8")
        return count_par_commune
    return None
    

# Exécution du pipeline
if __name__ == "__main__":
    df_label = clean_label()
    print(f"✅ Labels: {len(df_label)} lignes")
    
    df_collect = clean_collectivites()
    print(f"✅ Collectivités: {len(df_collect)} lignes")
    
    df_espaces_verts = clean_espaces_verts()
    print(f"✅ Espaces verts: {len(df_espaces_verts)} lignes")
    
    df_finess = clean_finess()
    print(f"✅ Finess: {len(df_finess)} lignes")
    
    df_associations = clean_associations()
    print(f"✅ Associations: {len(df_associations)} lignes")
    
    df_veterinaires = clean_veterinaires()
    print(f"✅ Vétérinaires: {len(df_veterinaires)} lignes")

    # Normalisation critique des clés avant toutes les jointures.
    df_label = fix_code(df_label)
    df_collect = fix_code(df_collect)
    df_espaces_verts = fix_code(df_espaces_verts)
    df_finess = fix_code(df_finess)
    df_associations = fix_code(df_associations)
    df_veterinaires = fix_code(df_veterinaires)

    # Fusion du label avec les collectivités
    df_merged = df_label.merge(
        df_collect,
        on="code_commune",
        how="left"
    )
    
    # Fusion avec espaces verts
    df_merged = df_merged.merge(df_espaces_verts, on="code_commune", how="left")
    df_merged["surface_verte"] = df_merged["surface_verte"].fillna(0)
    df_merged["nombre_parcs"] = df_merged["nombre_parcs"].fillna(0)
    
    # Fusion avec finess
    df_merged = df_merged.merge(df_finess, on="code_commune", how="left")
    
    # Fusion avec associations
    df_merged = df_merged.merge(df_associations, on="code_commune", how="left")
    
    # Fusion avec vétérinaires
    if df_veterinaires is not None and not df_veterinaires.empty:
        df_merged = df_merged.merge(df_veterinaires, on="code_commune", how="left")
        df_merged["nombre_veterinaires"] = df_merged["nombre_veterinaires"].fillna(0)

    # Export des datasets finaux (version standard + version utilisée par l'app)
    df_merged.to_csv(os.path.join(DATA_FINAL, "dataset_complet.csv"), index=False, encoding="utf-8")
    df_merged.to_csv(os.path.join(DATA_FINAL, "dataset_complet_vf.csv"), index=False, encoding="utf-8")
    print(f"\n✅ Dataset final: {len(df_merged)} lignes")
    print(f"📊 Colonnes: {list(df_merged.columns)}")
