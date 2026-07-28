"""
Cree un echantillon aleatoire reproductible de 50 experiences
a partir du CSV reduit des emotions.

Tirage independant : aucun controle de chevauchement n'est fait avec les
echantillons precedents (20, 500, 1000, 10000). Certaines experiences
peuvent donc s'y retrouver.

La graine differe de celle des tirages precedents (42) pour garantir un
tirage reellement nouveau, tout en restant strictement replicable.

Usage :
    python echantillon_50.py
"""

import pandas as pd

# --- Parametres ---------------------------------------------------------
FICHIER_ENTREE = "JDMA_emotions_2026_05_08_reduit.csv"
FICHIER_SORTIE = "JDMA_emotions_echantillon_50.csv"
TAILLE = 50
SEED = 20260728  # graine fixe -> echantillon identique a chaque execution

# --- Chargement ---------------------------------------------------------
df = pd.read_csv(FICHIER_ENTREE)

# --- Echantillonnage ----------------------------------------------------
# random_state=SEED garantit la replicabilite :
# tant que le fichier d'entree et la graine ne changent pas,
# on obtient exactement les memes 50 lignes.
echantillon = df.sample(n=TAILLE, random_state=SEED)

# --- Sauvegarde ---------------------------------------------------------
echantillon.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")

print(f"{len(echantillon)} experiences echantillonnees (seed={SEED}).")
print(f"Fichier ecrit : {FICHIER_SORTIE}")
