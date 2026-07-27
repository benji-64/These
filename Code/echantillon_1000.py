"""
Crée un échantillon aléatoire reproductible de 1000 expériences
à partir du CSV réduit des émotions.

Usage :
    python echantillon_1000.py
"""

import pandas as pd

# --- Paramètres ---------------------------------------------------------
FICHIER_ENTREE = "JDMA_emotions_2026_05_08_reduit.csv"
FICHIER_SORTIE = "JDMA_emotions_echantillon_1000.csv"
TAILLE = 1000
SEED = 42  # graine fixe -> échantillon identique à chaque exécution

# --- Chargement ---------------------------------------------------------
df = pd.read_csv(FICHIER_ENTREE)

# --- Échantillonnage ----------------------------------------------------
# random_state=SEED garantit la réplicabilité :
# tant que le fichier d'entrée et la graine ne changent pas,
# on obtient exactement les mêmes 1000 lignes.
echantillon = df.sample(n=TAILLE, random_state=SEED)

# --- Sauvegarde ---------------------------------------------------------
echantillon.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")

print(f"{len(echantillon)} experiences echantillonnees (seed={SEED}).")
print(f"Fichier ecrit : {FICHIER_SORTIE}")
