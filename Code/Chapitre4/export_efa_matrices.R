# export_efa_matrices.R
# ─────────────────────────────────────────────────────────────────────────────
# À exécuter une fois, depuis Code/Chapitre4/, après la compilation de
# EFA_emotions.qmd. Écrit la matrice de patrons complète (28 × 5) et la matrice
# de corrélations entre facteurs Φ, que sorties_efa/ ne contient pas :
# loadings_solution_finale.csv ne conserve que les deux charges les plus fortes
# par item, ce qui suffit à documenter la règle .40/.30/.20 mais pas à calculer
# des scores factoriels.
#
# Sans ces fichiers, ants_section44.py bascule sur une approximation en
# structure simple (charges croisées forcées à zéro) et le signale.

efa <- readRDS("sorties_efa/efa_final.rds")

# Matrice de patrons Λ : items en lignes, facteurs en colonnes.
lambda <- unclass(efa$loadings)
write.csv(lambda, "sorties_efa/pattern_matrix.csv", fileEncoding = "UTF-8")

# Corrélations entre facteurs Φ (rotation oblimin). Non utilisée par les scores
# de Bartlett, mais nécessaire si l'on veut passer aux scores de régression.
if (!is.null(efa$Phi)) {
  write.csv(efa$Phi, "sorties_efa/phi_facteurs.csv", fileEncoding = "UTF-8")
}

# Unicités Ψ, en redondance de la colonne u2 de structure_finale.csv — sert de
# contrôle de cohérence entre les deux exports.
write.csv(data.frame(Item = names(efa$uniquenesses),
                     u2   = as.numeric(efa$uniquenesses)),
          "sorties_efa/uniquenesses.csv",
          row.names = FALSE, fileEncoding = "UTF-8")

cat("Écrit :\n",
    "  sorties_efa/pattern_matrix.csv  (", nrow(lambda), "×", ncol(lambda), ")\n",
    "  sorties_efa/phi_facteurs.csv\n",
    "  sorties_efa/uniquenesses.csv\n")
