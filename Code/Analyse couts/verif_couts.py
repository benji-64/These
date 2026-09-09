"""
Contrôle des sorties de JDMA_couts_multimodel.py.

À lancer dans le dossier des résultats, une fois la campagne terminée :

    python verif_couts.py

Ne produit aucun fichier, n'analyse rien : il vérifie seulement que les
fichiers sont exploitables avant que tu bâtisses une analyse d'accord dessus.
Un défaut d'alignement entre deux fichiers rendrait tout kappa ou alpha
silencieusement faux — c'est le contrôle qui compte le plus ici.

Options :
    BASE=JDMA_couts_10000.csv   racine des sorties (défaut)
    INPUT=JDMA_emotions_echantillon_10000.csv   corpus de référence
"""

import glob
import os
import sys

import pandas as pd

BASE = os.environ.get("BASE", "JDMA_couts_10000.csv")
INPUT = os.environ.get("INPUT", "JDMA_emotions_echantillon_10000.csv")
DIMS = ("apprentissage", "conformite", "psychologique")
ID_COL = "ID expérience"
VALEURS = {0, 1, 2, 3}

racine, ext = os.path.splitext(BASE)
anomalies = []


def signaler(message):
    anomalies.append(message)
    print(f"  ANOMALIE : {message}")


# ---------------------------------------------------------------------------
# 1. Rapport d'exécution
# ---------------------------------------------------------------------------
print("=" * 72)
print("1. RAPPORT D'EXÉCUTION")
print("=" * 72)

rapport_path = f"{racine}__rapport_modeles.csv"
if not os.path.exists(rapport_path):
    signaler(
        f"{rapport_path} absent : la campagne ne s'est pas terminée "
        "normalement (interruption avant l'écriture du récapitulatif)."
    )
else:
    rapport = pd.read_csv(rapport_path)
    print(rapport.to_string(index=False))
    echecs = rapport.loc[~rapport["success"].astype(bool), "model_slug"]
    if len(echecs):
        signaler(f"modèles en échec : {list(echecs)}")

# ---------------------------------------------------------------------------
# 2. Shards résiduels
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("2. SHARDS RÉSIDUELS")
print("=" * 72)

shards = sorted(glob.glob(f"{racine}__*.shard*{ext}"))
if shards:
    signaler(
        f"{len(shards)} shard(s) non fusionné(s) : "
        f"{[os.path.basename(s) for s in shards]}. "
        "Leur présence signale un modèle interrompu en cours de route."
    )
else:
    print("  Aucun. Toutes les fusions se sont achevées.")

# ---------------------------------------------------------------------------
# 3. Corpus de référence
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("3. CORPUS DE RÉFÉRENCE")
print("=" * 72)

reference = None
if not os.path.exists(INPUT):
    print(f"  {INPUT} introuvable : contrôle d'alignement limité.")
else:
    reference = pd.read_csv(INPUT)
    print(f"  {INPUT} : {len(reference)} verbatims")

# ---------------------------------------------------------------------------
# 4. Fichiers de sortie
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("4. FICHIERS DE SORTIE")
print("=" * 72)

motif = f"{racine}__*{ext}"
sorties = [
    f
    for f in sorted(glob.glob(motif))
    if ".shard" not in f and "rapport_modeles" not in f
]

if not sorties:
    signaler(f"aucun fichier de sortie ne correspond à {motif}")
    print("\nARRÊT : rien à vérifier.")
    sys.exit(1)

tables = {}

for chemin in sorties:
    slug = os.path.basename(chemin)[len(os.path.basename(racine)) + 2:-len(ext)]
    print(f"\n--- {slug} ---")
    df = pd.read_csv(chemin)
    tables[slug] = df

    print(f"  lignes : {len(df)}")
    if reference is not None and len(df) != len(reference):
        signaler(
            f"{slug} : {len(df)} lignes contre {len(reference)} dans le corpus"
        )

    manquantes = [d for d in DIMS if d not in df.columns]
    if manquantes:
        signaler(f"{slug} : dimensions absentes {manquantes}")
        continue

    for dim in DIMS:
        col = df[dim]
        n_vides = int(col.isna().sum())
        taux = 1 - n_vides / len(df) if len(df) else 0

        hors = sorted(
            int(v)
            for v in set(col.dropna().astype(int).unique()) - VALEURS
        )

        distribution = (
            col.value_counts(dropna=False)
            .sort_index()
            .to_dict()
        )
        detail = "  ".join(
            f"{k}:{v}" for k, v in distribution.items()
        )
        print(f"  {dim:15s} {taux:6.1%} codés   {detail}")

        if n_vides:
            signaler(f"{slug} / {dim} : {n_vides} valeurs manquantes")
        if hors:
            signaler(f"{slug} / {dim} : valeurs hors 0-3 {hors}")

# ---------------------------------------------------------------------------
# 5. Alignement entre fichiers
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("5. ALIGNEMENT DES LIGNES")
print("=" * 72)
print("  Contrôle décisif : une analyse d'accord compare les fichiers ligne")
print("  à ligne. Un décalage la rendrait fausse sans lever d'erreur.")
print()

if ID_COL not in next(iter(tables.values())).columns:
    signaler(f"colonne {ID_COL!r} absente : alignement invérifiable")
else:
    attendu = None
    source = None

    if reference is not None and ID_COL in reference.columns:
        attendu = reference[ID_COL].tolist()
        source = os.path.basename(INPUT)

    for slug, df in tables.items():
        ids = df[ID_COL].tolist()

        if attendu is None:
            attendu, source = ids, slug
            print(f"  Référence : {source}")
            continue

        if ids == attendu:
            print(f"  {slug:30s} aligné sur {source}")
        elif sorted(ids) == sorted(attendu):
            signaler(
                f"{slug} : mêmes identifiants que {source} mais dans un "
                "ordre différent. Trie sur ID avant toute comparaison."
            )
        else:
            manquants = len(set(attendu) - set(ids))
            surplus = len(set(ids) - set(attendu))
            signaler(
                f"{slug} : identifiants différents de {source} "
                f"({manquants} absents, {surplus} en trop)"
            )

# ---------------------------------------------------------------------------
# 6. Verdict
# ---------------------------------------------------------------------------
print()
print("=" * 72)
if anomalies:
    print(f"VERDICT : {len(anomalies)} anomalie(s)")
    print("=" * 72)
    for a in anomalies:
        print(f"  - {a}")
    sys.exit(1)

print("VERDICT : tout est conforme")
print("=" * 72)
print(f"  {len(tables)} modèles, {len(next(iter(tables.values())))} verbatims,")
print("  trois dimensions complètes, lignes alignées.")
print("  Les fichiers sont exploitables pour l'analyse d'accord.")
