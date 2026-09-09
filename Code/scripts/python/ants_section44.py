#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ants_section44.py — Préparation des données et des figures de la section 4.4
« Validation longitudinale : le cas France Titres – ANTS »

Chaîne :
    emotions41_travail.csv               (scores mDeBERTa, 41 étiquettes, 160 962 verbatims)
  + sorties_efa/structure_finale.csv     (solution AFE retenue : 28 items, 5 facteurs)
  + sorties_efa/pattern_matrix.csv       (matrice de patrons complète 28×5 — export_efa_matrices.R)
  + data/raw/ditp_2026_07_31.csv         (métadonnées : date, typologies)
  + Chapitre4/chronologie_ants.csv       (jalons externes, établis AVANT lecture des séries)
    → outputs/ch4_ants/tables/*.csv
    → outputs/ch4_ants/figures/*.pdf|*.png

Décisions méthodologiques encodées ici, et pourquoi :

1.  Les scores de dimension sont des SCORES FACTORIELS DE BARTLETT, pas des
    moyennes d'items. Bartlett ne requiert que la matrice de patrons Λ et les
    unicités Ψ — toutes deux issues de l'AFE de 4.2 — et fournit un estimateur
    non biaisé de f. La méthode de régression (Thurstone) exigerait Φ, que le
    script R n'exporte pas. Un composite pondéré 0–1 est calculé en parallèle,
    comme lecture de repli et contrôle de robustesse.

2.  L'AFE a été estimée sur des corrélations de SPEARMAN. Les items sont donc
    rangés puis standardisés (rangs centrés-réduits) avant scoring, de sorte que
    la matrice implicite du scoring soit celle qui a servi à l'extraction.
    Conséquence de lecture : les scores sont relatifs au corpus entier. Une
    moyenne mensuelle de +0,30 signifie « 0,30 écart-type au-dessus de la moyenne
    JDMA toutes typologies confondues », et non un niveau absolu.

3.  Le volume ANTS est rapporté en PART DU TOTAL JDMA du mois. La notoriété de la
    plateforme croît continûment depuis mars 2019 ; une série brute confondrait
    crise du service et diffusion du dispositif. Le volume brut est néanmoins
    tracé, en grisé, pour rendre l'écart visible.

4.  Une SÉRIE DE CONTRÔLE hors-ANTS est calculée à l'identique. Sans elle, une
    dérive de la plateforme (élargissement des démarches couvertes, changement de
    public) serait indiscernable d'un choc propre à France Titres.

5.  Les verbatims tronqués à 512 tokens (tronque == 1) sont RETIRÉS. Le retrait
    n'est pas neutre — les verbatims longs sont plus souvent des récits de
    difficulté — donc la part de tronqués par mois est elle-même tracée, ainsi
    que la longueur médiane, qui porte la trace du plafond du formulaire JDMA
    (1 000 signes fin 2021, 2 000 dès 2022-T2).

Usage :
    python ants_section44.py
    python ants_section44.py --raw ../../data/raw/2026_05_12_DITP.csv --min-n 40
    python ants_section44.py --no-figures        # tables seules
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Chemins
# ─────────────────────────────────────────────────────────────────────────────

CODE = Path(__file__).resolve().parents[2]          # .../Thèse/Code
CH4 = CODE / "Chapitre4"
EFA = CH4 / "sorties_efa"

F_EMOTIONS = CH4 / "emotions41_travail.csv"
F_STRUCTURE = EFA / "structure_finale.csv"
F_PATTERN = EFA / "pattern_matrix.csv"              # optionnel, cf. export_efa_matrices.R
F_RAW_DEFAULT = CODE / "data" / "raw" / "ditp_2026_07_31.csv"
F_CHRONO = CH4 / "chronologie_ants.csv"

OUT = CODE / "outputs" / "ch4_ants"
OUT_TAB = OUT / "tables"
OUT_FIG = OUT / "figures"

# ─────────────────────────────────────────────────────────────────────────────
# Paramètres
# ─────────────────────────────────────────────────────────────────────────────

TYPOLOGIE_CIBLE = "France Titres - ANTS"
TYPO_COLS = ["Intitulé Typologie 1", "Intitulé Typologie 2", "Intitulé Typologie 3"]
COL_ID_RAW = "ID expérience"

# Étiquetage des facteurs par item d'ancrage — repris à l'identique du bloc
# `ANCRES` de EFA_emotions.qmd. Les libellés MR1…MR5 de psych changent d'ordre
# d'un tirage à l'autre ; l'ancrage garantit que 4.4 nomme les mêmes dimensions
# que 4.2, ou s'arrête.
ANCRES = {
    "Bonheur": "Contentement",
    "Résignation": "Désillusion",
    "Anxiété": "Détresse",
    "Étonnement": "Perplexité",
    "Indignation": "Colère morale",
}

ORDRE_DIM = ["Contentement", "Perplexité", "Détresse", "Colère morale", "Désillusion"]

COULEURS = {
    "Contentement": "#2e7d32",
    "Perplexité": "#ef6c00",
    "Détresse": "#6a1b9a",
    "Colère morale": "#c62828",
    "Désillusion": "#1565c0",
}

CHUNK = 200_000


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────

def log(msg: str = "") -> None:
    print(msg, flush=True)


def section(titre: str) -> None:
    log()
    log("─" * 78)
    log(f"  {titre}")
    log("─" * 78)


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.lower().replace(" ", "_").replace("'", "")


def exiger(chemin: Path, aide: str = "") -> Path:
    if not chemin.exists():
        log(f"\n✗ Fichier introuvable : {chemin}")
        if aide:
            log(f"  {aide}")
        sys.exit(1)
    return chemin


# ─────────────────────────────────────────────────────────────────────────────
# 1. Solution factorielle
# ─────────────────────────────────────────────────────────────────────────────

def charger_solution():
    """Retourne (structure, noms_facteurs, Lambda, Psi, pattern_complet)."""
    section("1. Solution factorielle retenue en 4.2")

    struct = pd.read_csv(exiger(F_STRUCTURE), encoding="utf-8-sig")
    items = struct["Item"].tolist()
    facteurs = sorted(struct["Facteur"].unique())

    # Étiquetage par ancrage : échoue bruyamment plutôt que de nommer au hasard.
    noms = {}
    for ancre, nom in ANCRES.items():
        sel = struct.loc[struct["Item"] == ancre, "Facteur"]
        if len(sel) != 1:
            log(f"\n✗ Ancre « {ancre} » absente ou dupliquée dans structure_finale.csv.")
            log("  La solution AFE a changé : mettre à jour ANCRES avant de poursuivre.")
            sys.exit(1)
        noms[sel.iloc[0]] = nom
    manquants = [f for f in facteurs if f not in noms]
    if manquants:
        log(f"\n✗ Facteurs non étiquetés : {manquants}. Compléter ANCRES.")
        sys.exit(1)

    log(f"  {len(items)} items, {len(facteurs)} facteurs.")
    for f in facteurs:
        log(f"    {f} → {noms[f]:<15} ({(struct['Facteur'] == f).sum()} items)")

    # Matrice de patrons.
    if F_PATTERN.exists():
        pattern_complet = True
        lam = pd.read_csv(F_PATTERN, encoding="utf-8-sig", index_col=0).loc[items]
        lam.columns = [noms.get(c, c) for c in lam.columns]
        log(f"\n  Matrice de patrons complète : {F_PATTERN.name} ({lam.shape[0]}×{lam.shape[1]}).")
    else:
        pattern_complet = False
        lam = pd.DataFrame(0.0, index=items, columns=[noms[f] for f in facteurs])
        for _, r in struct.iterrows():
            lam.loc[r["Item"], noms[r["Facteur"]]] = r["Principale"]
        log(f"\n  ⚠  {F_PATTERN.name} absent : approximation en structure simple")
        log("     (charges principales seules, charges croisées forcées à zéro).")
        log("     Exécuter export_efa_matrices.R pour obtenir la matrice complète.")

    psi = np.clip(struct.set_index("Item").loc[items, "u2"].to_numpy(float), 1e-4, None)
    return struct, noms, lam, psi, pattern_complet


def poids_bartlett(lam: pd.DataFrame, psi: np.ndarray) -> pd.DataFrame:
    """
    W = Ψ⁻¹ Λ (Λ' Ψ⁻¹ Λ)⁻¹, de sorte que f̂ = z W.

    Estimateur des moindres carrés pondérés de f dans z = Λf + e, Cov(e) = Ψ.
    Non biaisé, valable en rotation oblique, et ne requiert pas Φ.
    """
    L = lam.to_numpy(float)
    Pinv = np.diag(1.0 / psi)
    W = Pinv @ L @ np.linalg.inv(L.T @ Pinv @ L)
    return pd.DataFrame(W, index=lam.index, columns=lam.columns)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Scores individuels
# ─────────────────────────────────────────────────────────────────────────────

def charger_scores(lam: pd.DataFrame, psi: np.ndarray):
    section("2. Scores de dimension par verbatim")

    exiger(F_EMOTIONS)
    items = lam.index.tolist()
    base_cols = ["id_experience", "date_publication", "n_car", "tronque"]
    df = pd.read_csv(F_EMOTIONS, encoding="utf-8-sig", usecols=base_cols + items)
    log(f"  {len(df):,} verbatims scorés chargés.")

    df["date_publication"] = pd.to_datetime(df["date_publication"], errors="coerce")
    df = df.dropna(subset=["date_publication"])

    # Traçabilité du retrait des tronqués, AVANT filtrage.
    tmp = df.assign(_m=df["date_publication"].dt.to_period("M").astype(str))
    part_tronq = (
        tmp.groupby("_m")
        .agg(n_total=("tronque", "size"),
             n_tronque=("tronque", "sum"),
             n_car_median=("n_car", "median"),
             n_car_p90=("n_car", lambda s: s.quantile(0.90)))
        .reset_index().rename(columns={"_m": "mois"})
    )
    part_tronq["part_tronque_pct"] = 100 * part_tronq["n_tronque"] / part_tronq["n_total"]

    n_av = len(df)
    df = df[df["tronque"] != 1].copy()
    log(f"  {n_av - len(df):,} verbatims tronqués à 512 tokens retirés "
        f"({100 * (n_av - len(df)) / n_av:.2f} %).")

    # Rangs centrés-réduits : rend le scoring cohérent avec les corrélations de
    # Spearman sur lesquelles l'AFE a été estimée.
    Z = df[items].rank(method="average").to_numpy(float)
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)

    W = poids_bartlett(lam, psi)
    F = Z @ W.to_numpy()
    for j, dim in enumerate(W.columns):
        s = F[:, j]
        df[dim] = (s - s.mean()) / s.std(ddof=1)   # comparabilité entre dimensions

    # Lecture de repli : composite 0–1 pondéré par la charge principale.
    for dim in lam.columns:
        w = lam[dim].clip(lower=0)
        sel = w[w > 0.30].index.tolist()
        if sel:
            ww = w.loc[sel].to_numpy()
            df[f"{dim}__brut"] = (df[sel].to_numpy() @ ww) / ww.sum()

    dims = list(lam.columns)
    df["tag"] = df[dims].idxmax(axis=1)   # lecture secondaire, plus intuitive

    log(f"  {len(df):,} verbatims conservés, {len(dims)} scores factoriels calculés.")
    log("\n  Corrélations entre scores (Bartlett, rotation oblique → non orthogonaux) :")
    log(df[[d for d in ORDRE_DIM if d in dims]].corr().round(2).to_string())

    return df, part_tronq


# ─────────────────────────────────────────────────────────────────────────────
# 3. Métadonnées brutes → indicateur ANTS
# ─────────────────────────────────────────────────────────────────────────────

def charger_meta(raw_path: Path) -> pd.DataFrame:
    section("3. Métadonnées DITP et repérage de France Titres – ANTS")

    exiger(raw_path)
    cols = [COL_ID_RAW] + TYPO_COLS
    morceaux, lu = [], 0
    for ch in pd.read_csv(raw_path, sep=";", encoding="utf-8-sig", usecols=cols,
                          dtype=str, chunksize=CHUNK, on_bad_lines="skip"):
        lu += len(ch)
        est_ants = np.zeros(len(ch), dtype=bool)
        for c in TYPO_COLS:
            est_ants |= ch[c].fillna("").str.strip().eq(TYPOLOGIE_CIBLE).to_numpy()
        morceaux.append(pd.DataFrame({
            "id_experience": pd.to_numeric(ch[COL_ID_RAW], errors="coerce"),
            "est_ants": est_ants,
        }))
    meta = (pd.concat(morceaux, ignore_index=True)
            .dropna(subset=["id_experience"])
            .drop_duplicates(subset="id_experience"))
    meta["id_experience"] = meta["id_experience"].astype("int64")

    log(f"  {lu:,} lignes brutes lues, {len(meta):,} identifiants uniques.")
    log(f"  {meta['est_ants'].sum():,} verbatims « {TYPOLOGIE_CIBLE} » "
        f"({100 * meta['est_ants'].mean():.2f} % du corpus).")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# 4. Agrégation temporelle
# ─────────────────────────────────────────────────────────────────────────────

def agreger(df: pd.DataFrame, dims: list, freq: str, min_n: int) -> pd.DataFrame:
    """
    Séries ANTS et hors-ANTS à la fréquence demandée ('M' ou 'Q').
    Format long : periode × groupe, avec moyenne, demi-IC 95 %, effectif,
    part du total JDMA et proportions de tag dominant.
    """
    d = df.copy()
    d["periode"] = d["date_publication"].dt.to_period(freq)
    total = d.groupby("periode").size().rename("n_jdma")

    lignes = []
    for (per, groupe), g in d.groupby(["periode", "groupe"], observed=True):
        base = {"periode": str(per), "groupe": groupe, "n": len(g)}
        for dim in dims:
            se = g[dim].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
            base[f"{dim}__moy"] = g[dim].mean()
            base[f"{dim}__ic95"] = 1.96 * se
            if f"{dim}__brut" in g:
                base[f"{dim}__brut_moy"] = g[f"{dim}__brut"].mean()
            base[f"tag_{dim}__pct"] = 100 * (g["tag"] == dim).mean()
        lignes.append(base)

    out = pd.DataFrame(lignes).merge(
        total.reset_index().assign(periode=lambda x: x["periode"].astype(str)),
        on="periode", how="left")
    out["part_jdma_pct"] = 100 * out["n"] / out["n_jdma"]
    out["sous_seuil"] = out["n"] < min_n

    n_faibles = int(out.loc[out["groupe"] == "ANTS", "sous_seuil"].sum())
    if n_faibles:
        log(f"  ⚠  {n_faibles} période(s) ANTS sous le seuil de {min_n} verbatims "
            f"(fréquence {freq}) : moyennes instables, marquées `sous_seuil`.")
    return out.sort_values(["groupe", "periode"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Chronologie externe
# ─────────────────────────────────────────────────────────────────────────────

GABARIT_CHRONO = """date,libelle,court,source
# Jalons de la chronologie France Titres - ANTS, établis À PARTIR DE SOURCES
# EXTERNES et AVANT tout examen des séries émotionnelles. Une ligne par jalon.
#   date    : AAAA-MM-JJ (ou AAAA-MM-01 si seul le mois est connu)
#   libelle : formulation complète, telle qu'elle apparaîtra en note de figure
#   court   : 2 à 4 mots, étiquette portée sur le graphique
#   source  : référence vérifiable (rapport, décret, article de presse daté)
# Les lignes commençant par # sont ignorées. Supprimer les exemples ci-dessous.
#
# 2022-04-01,Exemple de jalon à remplacer,Exemple,À COMPLÉTER
"""


def charger_chronologie() -> pd.DataFrame:
    if not F_CHRONO.exists():
        F_CHRONO.write_text(GABARIT_CHRONO, encoding="utf-8")
        log(f"\n  ⚠  Gabarit de chronologie créé : {F_CHRONO}")
        log("     Le remplir à partir de sources externes, puis relancer.")
        return pd.DataFrame(columns=["date", "libelle", "court", "source"])

    ch = pd.read_csv(F_CHRONO, encoding="utf-8-sig", comment="#")
    if ch.empty:
        log(f"\n  ⚠  {F_CHRONO.name} ne contient aucun jalon : figures non annotées.")
        return ch
    ch["date"] = pd.to_datetime(ch["date"], errors="coerce")
    ch = ch.dropna(subset=["date"]).sort_values("date")
    log(f"\n  {len(ch)} jalon(s) chronologique(s) chargé(s).")
    return ch


# ─────────────────────────────────────────────────────────────────────────────
# 6. Figures
# ─────────────────────────────────────────────────────────────────────────────

def per_to_dt(s: pd.Series) -> pd.Series:
    freq = "M" if s.astype(str).str.len().max() == 7 else "Q"
    return pd.PeriodIndex(s.astype(str), freq=freq).to_timestamp()


def annoter(ax, chrono: pd.DataFrame, y_frac: float = 0.97) -> None:
    if chrono is None or chrono.empty:
        return
    for _, r in chrono.iterrows():
        ax.axvline(r["date"], color="0.35", lw=0.9, ls=(0, (4, 3)), zorder=0)
        ax.annotate(str(r["court"]), xy=(r["date"], y_frac),
                    xycoords=("data", "axes fraction"),
                    rotation=90, va="top", ha="right", fontsize=7.5, color="0.3")


def griser_sous_seuil(ax, ants: pd.DataFrame, etiquette: bool = False) -> None:
    """
    Ombre les périodes où l'effectif ANTS passe sous le seuil. La ligne de base
    2019–2021 repose sur une quinzaine de verbatims par mois : sans ce repère
    visuel, son bruit se lit comme de la variation substantielle.
    """
    sub = ants[ants["sous_seuil"]]
    if sub.empty:
        return
    fin = sub["t"].max() + pd.Timedelta(days=20)
    ax.axvspan(ants["t"].min(), fin, color="0.85", alpha=0.35, lw=0, zorder=-5)
    if etiquette:
        ax.text(ants["t"].min(), 0.03, "  effectif mensuel sous le seuil",
                transform=ax.get_xaxis_transform(), fontsize=7, color="0.45", va="bottom")


def faire_figures(mens, part_tronq, dims, chrono):
    section("6. Figures")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "figure.dpi": 120,
    })

    def sauver(fig, nom):
        for ext in ("pdf", "png"):
            fig.savefig(OUT_FIG / f"{nom}.{ext}", dpi=200, bbox_inches="tight")
        log(f"    → figures/{nom}.pdf|.png")
        plt.close(fig)

    ants = mens[mens["groupe"] == "ANTS"].copy()
    hors = mens[mens["groupe"] == "Hors ANTS"].copy()
    for d in (ants, hors):
        d["t"] = per_to_dt(d["periode"])
    ordre = [d for d in ORDRE_DIM if d in dims]

    def axe_temps(ax):
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # ── F1 : volume, en part du total puis en brut ───────────────────────────
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(ants["t"], ants["part_jdma_pct"], color="#b71c1c", lw=1.6)
    a1.fill_between(ants["t"], 0, ants["part_jdma_pct"], color="#b71c1c", alpha=0.10)
    a1.set_ylabel("Part du total JDMA du mois (%)")
    a1.set_title("Poids de France Titres – ANTS dans le flux mensuel du JDMA", loc="left")
    annoter(a1, chrono)
    a2.plot(ants["t"], ants["n"], color="0.55", lw=1.2)
    a2.set_ylabel("Volume brut (n)")
    a2.set_xlabel("Mois de publication")
    a2.text(0.01, 0.92, "série brute — confond crise du service et diffusion de la plateforme",
            transform=a2.transAxes, fontsize=7.5, color="0.4", va="top")
    axe_temps(a2)
    sauver(fig, "f1_volume_part_jdma")

    # ── F2 : les cinq dimensions, ANTS ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for dim in ordre:
        y, e = ants[f"{dim}__moy"], ants[f"{dim}__ic95"]
        ax.plot(ants["t"], y, color=COULEURS[dim], lw=1.7, label=dim)
        ax.fill_between(ants["t"], y - e, y + e, color=COULEURS[dim], alpha=0.13, lw=0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("Score factoriel moyen (écarts-types, corpus complet)")
    ax.set_xlabel("Mois de publication")
    ax.set_title("Composition émotionnelle des retours France Titres – ANTS", loc="left")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    griser_sous_seuil(ax, ants, etiquette=True)
    annoter(ax, chrono)
    axe_temps(ax)
    sauver(fig, "f2_dimensions_ants")

    # ── F3 : ANTS vs hors-ANTS, un panneau par dimension ─────────────────────
    fig, axes = plt.subplots(len(ordre), 1, figsize=(9, 2.0 * len(ordre)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, dim in zip(axes, ordre):
        ax.plot(hors["t"], hors[f"{dim}__moy"], color="0.6", lw=1.2, ls="--",
                label="Reste du JDMA")
        y, e = ants[f"{dim}__moy"], ants[f"{dim}__ic95"]
        ax.plot(ants["t"], y, color=COULEURS[dim], lw=1.7, label="France Titres – ANTS")
        ax.fill_between(ants["t"], y - e, y + e, color=COULEURS[dim], alpha=0.15, lw=0)
        ax.axhline(0, color="0.3", lw=0.7)
        ax.set_ylabel(dim, fontsize=8.5)
        griser_sous_seuil(ax, ants)
        annoter(ax, chrono)
    axes[0].legend(ncol=2, frameon=False, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("Mois de publication")
    axe_temps(axes[-1])
    fig.suptitle("Série de contrôle : ANTS rapporté au reste de la plateforme",
                 x=0.09, ha="left", fontsize=10)
    sauver(fig, "f3_controle_hors_ants")

    # ── F4 : écart ANTS − hors-ANTS, matrice mois × dimension ────────────────
    h = hors.set_index("periode")
    M = np.vstack([ants[f"{dim}__moy"].to_numpy()
                   - h.reindex(ants["periode"])[f"{dim}__moy"].to_numpy()
                   for dim in ordre])

    # Les mois sous seuil sont masqués plutôt que tracés : sur une carte de
    # chaleur, une moyenne calculée sur 12 verbatims produit une case saturée
    # qui écrase toute l'échelle de couleur et donne au bruit l'apparence d'un
    # effet. L'échelle est en outre bornée au 98ᵉ centile.
    masque = ants["sous_seuil"].to_numpy()
    Mm = np.ma.masked_array(M, mask=np.tile(masque, (len(ordre), 1)))
    lim = float(np.nanpercentile(np.abs(Mm.compressed()), 98)) if Mm.count() else 1.0

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.88")

    fig, ax = plt.subplots(figsize=(11, 2.8))
    im = ax.imshow(Mm, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim,
                   interpolation="nearest",
                   extent=[mdates.date2num(ants["t"].iloc[0]),
                           mdates.date2num(ants["t"].iloc[-1]),
                           len(ordre) - 0.5, -0.5])
    ax.set_yticks(range(len(ordre)))
    ax.set_yticklabels(ordre, fontsize=8.5)
    ax.xaxis_date()
    axe_temps(ax)
    ax.grid(False)
    ax.set_xlabel("Mois de publication")
    ax.set_title("Écart à la plateforme, dimension par dimension "
                 "(rouge = surexprimé chez ANTS ; gris = effectif sous seuil)",
                 loc="left", fontsize=9.5)
    fig.colorbar(im, ax=ax, pad=0.01, extend="both", label="Écart (écarts-types)")
    annoter(ax, chrono, y_frac=0.99)
    sauver(fig, "f4_desynchronisation")

    # ── F5 : tag dominant, lecture secondaire ────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.stackplot(ants["t"], *[ants[f"tag_{d}__pct"] for d in ordre],
                 colors=[COULEURS[d] for d in ordre], labels=ordre, alpha=0.85)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Part des verbatims (%)")
    ax.set_xlabel("Mois de publication")
    ax.set_title("Lecture secondaire : dimension dominante par verbatim", loc="left")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    annoter(ax, chrono)
    axe_temps(ax)
    sauver(fig, "f5_tag_dominant")

    # ── F6 : contrôles d'artefact (troncature, plafond du formulaire) ────────
    pt = part_tronq.copy()
    pt["t"] = per_to_dt(pt["mois"])
    fig, (b1, b2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    b1.plot(pt["t"], pt["part_tronque_pct"], color="#5d4037", lw=1.4)
    b1.set_ylabel("Verbatims tronqués (%)")
    b1.set_title("Contrôles d'artefact de mesure", loc="left")
    b2.plot(pt["t"], pt["n_car_median"], color="0.35", lw=1.4, label="médiane")
    b2.plot(pt["t"], pt["n_car_p90"], color="0.65", lw=1.2, ls="--", label="9ᵉ décile")
    for seuil, txt in ((1000, "plafond 1 000 signes"), (2000, "plafond 2 000 signes")):
        b2.axhline(seuil, color="#c62828", lw=0.8, ls=":")
        b2.text(pt["t"].iloc[1], seuil, f" {txt}", fontsize=7, color="#c62828", va="bottom")
    b2.set_ylabel("Longueur (caractères)")
    b2.set_xlabel("Mois de publication")
    b2.legend(frameon=False, fontsize=8)
    axe_temps(b2)
    sauver(fig, "f6_controles_artefact")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Préparation de la section 4.4 (France Titres – ANTS)")
    p.add_argument("--raw", type=Path, default=F_RAW_DEFAULT,
                   help="export DITP brut contenant les typologies")
    p.add_argument("--min-n", type=int, default=30,
                   help="effectif ANTS en deçà duquel la moyenne de période est signalée")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    OUT_TAB.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    struct, noms, lam, psi, pattern_complet = charger_solution()
    df, part_tronq = charger_scores(lam, psi)
    meta = charger_meta(args.raw)

    section("4. Jointure et constitution des groupes")
    n_av = len(df)
    df = df.merge(meta, on="id_experience", how="inner")
    log(f"  {len(df):,} verbatims appariés ({n_av - len(df):,} sans métadonnée, écartés).")
    df["groupe"] = np.where(df["est_ants"], "ANTS", "Hors ANTS")
    log(df["groupe"].value_counts().to_string())

    dims = list(lam.columns)

    section("5. Séries temporelles")
    mens = agreger(df, dims, "M", args.min_n)
    trim = agreger(df, dims, "Q", args.min_n)

    ants_m = mens[mens["groupe"] == "ANTS"]
    log(f"  Mensuel : {len(ants_m)} périodes ANTS, "
        f"{ants_m['periode'].min()} → {ants_m['periode'].max()}")
    pre = ants_m[ants_m["periode"] < "2022-01"]
    if len(pre) and pre["n"].median() < args.min_n:
        log(f"  ⚠  Ligne de base pré-2022 mince (n médian = {pre['n'].median():.0f}/mois).")
        log("     Lire cette période sur les séries trimestrielles.")

    mens.to_csv(OUT_TAB / "series_mensuelles.csv", index=False, encoding="utf-8-sig")
    trim.to_csv(OUT_TAB / "series_trimestrielles.csv", index=False, encoding="utf-8-sig")
    part_tronq.to_csv(OUT_TAB / "controle_troncature.csv", index=False, encoding="utf-8-sig")
    struct.assign(Dimension=struct["Facteur"].map(noms)).to_csv(
        OUT_TAB / "correspondance_items_dimensions.csv", index=False, encoding="utf-8-sig")
    poids_bartlett(lam, psi).to_csv(OUT_TAB / "poids_bartlett.csv", encoding="utf-8-sig")
    df[["id_experience", "date_publication", "groupe", "tag"] + dims].to_csv(
        OUT_TAB / "scores_individuels.csv", index=False, encoding="utf-8-sig")
    log(f"\n  Tables écrites dans {OUT_TAB}")

    chrono = charger_chronologie()

    if not args.no_figures:
        faire_figures(mens, part_tronq, dims, chrono)

    section("Terminé")
    if not pattern_complet:
        log("  ⚠  Scores calculés en structure simple approchée. Exécuter")
        log("     export_efa_matrices.R puis relancer pour les scores exacts.")
    if chrono is None or chrono.empty:
        log(f"  ⚠  Renseigner {F_CHRONO.name} pour annoter les figures.")
    log(f"  Sorties : {OUT}")


if __name__ == "__main__":
    main()
