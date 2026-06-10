"""
extract_jdma.py — Filtre interactif sur JDMA_structure_2026_05_08.xlsx
Usage : python extract_jdma.py
        ou import et appel direct de get_filtered_data()
"""

import sys
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent.parent.parent / "JDMA_structure_2026_05_08.xlsx"
DATE_COL = "Date de publication"
CATEGORICAL_COLS = ["Structure", "Typologie", "Reseau"]


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------

def load_data(path: Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_excel(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Étape 1 — Filtre temporel
# ---------------------------------------------------------------------------

def ask_date_filter(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    date_min = df[DATE_COL].min()
    date_max = df[DATE_COL].max()
    print(f"\n── Filtre sur la période ──────────────────────────────────────")
    print(f"   Dates disponibles : {date_min.date()}  →  {date_max.date()}")

    while True:
        raw_start = input("   Date de début (YYYY-MM-DD) : ").strip()
        raw_end   = input("   Date de fin   (YYYY-MM-DD) : ").strip()
        try:
            start = pd.Timestamp(raw_start)
            end   = pd.Timestamp(raw_end)
        except ValueError:
            print("   ⚠  Format invalide. Utilisez YYYY-MM-DD.")
            continue

        if start > end:
            print("   ⚠  La date de début doit être antérieure à la date de fin.")
            continue

        mask = df[DATE_COL].between(start, end)
        if mask.sum() == 0:
            print(f"   ⚠  Aucune ligne dans cette plage ({start.date()} – {end.date()}). Réessayez.")
            continue

        print(f"   ✓  {mask.sum():,} lignes dans la plage sélectionnée.")
        return start, end


def apply_date_filter(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[df[DATE_COL].between(start, end)].copy()


# ---------------------------------------------------------------------------
# Étape 2 — Filtre catégoriel
# ---------------------------------------------------------------------------

def ask_column_choice() -> str:
    print(f"\n── Filtre catégoriel ──────────────────────────────────────────")
    for i, col in enumerate(CATEGORICAL_COLS, 1):
        print(f"   {i}. {col}")

    while True:
        raw = input("   Choisissez une colonne (numéro ou nom) : ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(CATEGORICAL_COLS):
            return CATEGORICAL_COLS[int(raw) - 1]
        if raw in CATEGORICAL_COLS:
            return raw
        print(f"   ⚠  Choix invalide. Entrez un numéro entre 1 et {len(CATEGORICAL_COLS)} ou le nom exact.")


def show_unique_values(df: pd.DataFrame, col: str, max_display: int = 30) -> None:
    vals = sorted(df[col].dropna().unique(), key=str)
    print(f"\n   Valeurs uniques disponibles pour « {col} » ({len(vals)} au total) :")
    for v in vals[:max_display]:
        print(f"      • {v}")
    if len(vals) > max_display:
        print(f"      … et {len(vals) - max_display} autres.")


def ask_categorical_filter(df: pd.DataFrame) -> tuple[str, str]:
    col = ask_column_choice()
    show_unique_values(df, col)

    while True:
        query = input(f"\n   Valeur à rechercher dans « {col} » (filtre « contient ») : ").strip()
        if not query:
            print("   ⚠  La valeur ne peut pas être vide.")
            continue

        mask = df[col].str.contains(query, case=False, na=False)
        if mask.sum() == 0:
            print(f"   ⚠  Aucun résultat pour « {query} » dans « {col} ». Réessayez.")
            continue

        print(f"   ✓  {mask.sum():,} lignes correspondent.")
        return col, query


def apply_categorical_filter(df: pd.DataFrame, col: str, query: str) -> pd.DataFrame:
    mask = df[col].str.contains(query, case=False, na=False)
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Étape 3 — Résultat
# ---------------------------------------------------------------------------

def display_result(df: pd.DataFrame) -> None:
    print(f"\n── Résultat ───────────────────────────────────────────────────")
    print(f"   {len(df):,} ligne(s) retournée(s).")
    if df.empty:
        return
    preview_cols = [DATE_COL, "Structure", "Typologie", "Reseau", "Description"]
    available = [c for c in preview_cols if c in df.columns]
    print("\n   Aperçu des 5 premières lignes :")
    print(df[available].head().to_string(index=False))


# ---------------------------------------------------------------------------
# Fonction principale réutilisable
# ---------------------------------------------------------------------------

def get_filtered_data(
    path: Path = DATA_FILE,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    col: str | None = None,
    query: str | None = None,
) -> pd.DataFrame:
    """
    Charge et filtre les données JDMA.

    En mode interactif (paramètres None), interroge l'utilisateur.
    En mode programmatique, utilise directement les paramètres fournis.
    """
    df = load_data(path)

    if start is None or end is None:
        start, end = ask_date_filter(df)
    df = apply_date_filter(df, start, end)

    if col is None or query is None:
        col, query = ask_categorical_filter(df)
    df = apply_categorical_filter(df, col, query)

    return df


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def main() -> pd.DataFrame:
    print("=" * 62)
    print("  Extraction JDMA — filtre interactif")
    print("=" * 62)

    if not DATA_FILE.exists():
        print(f"\n✗  Fichier introuvable : {DATA_FILE}")
        sys.exit(1)

    df_result = get_filtered_data()
    display_result(df_result)
    return df_result


if __name__ == "__main__":
    df_result = main()
