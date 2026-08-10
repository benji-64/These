## esem_comme_afe.R ------------------------------------------------------
## Affiche une solution ESEM (lavaan) dans le format d'un objet psych::fa,
## pour comparaison ligne a ligne avec l'AFE.
##
## Usage dans efa_emotions41_howard.qmd :
##   source("esem_comme_afe.R")
##   e_t <- esem_comme_afe(esem_target, reference = efa_rep)
##   print(e_t, cut = 0.39, sort = TRUE)          # format psych
##   kable(tableau_charges(e_t, cut = 0.39))      # format kable (HTML)
##   kable(comparer_afe_esem(efa_rep, e_t))
## -----------------------------------------------------------------------

library(lavaan)
library(psych)

# 1. Extraction ----------------------------------------------------------
#    lambda / psi / theta standardises : rotation deja appliquee par lavaan.

esem_comme_afe <- function(fit, reference = NULL, prefixe = "ESEM") {

  std <- lavaan::lavInspect(fit, "std")
  L   <- unclass(std$lambda)          # pattern standardise (items x facteurs)
  Phi <- unclass(std$psi)             # correlations entre facteurs
  u2  <- diag(std$theta)              # unicites standardisees

  # h2 = 1 - u2 ; identique a diag(L %*% Phi %*% t(L)) si pas de residus correles
  h2  <- 1 - u2
  com <- rowSums(L^2)^2 / rowSums(L^4)   # complexite de Hoffman

  # Ordre et signe des facteurs : arbitraires en ESEM.
  # Si une solution AFE est fournie, on aligne dessus (congruence de Tucker).
  if (!is.null(reference)) {
    Lr <- unclass(reference$loadings)
    stopifnot(nrow(Lr) == nrow(L))       # memes items, meme ordre
    C  <- psych::factor.congruence(Lr, L)          # ref x esem
    ordre <- rep(NA_integer_, ncol(Lr))
    dispo <- seq_len(ncol(L))
    for (i in seq_len(ncol(Lr))) {                  # appariement glouton
      j <- dispo[which.max(abs(C[i, dispo]))]
      ordre[i] <- j; dispo <- setdiff(dispo, j)
    }
    signe <- sign(C[cbind(seq_len(ncol(Lr)), ordre)])
    signe[signe == 0] <- 1
    L   <- sweep(L[, ordre, drop = FALSE], 2, signe, "*")
    Phi <- Phi[ordre, ordre, drop = FALSE]
    Phi <- outer(signe, signe) * Phi
    colnames(L) <- colnames(Phi) <- rownames(Phi) <- colnames(Lr)
  } else {
    ordre <- order(colSums(L^2), decreasing = TRUE)  # comme psych : SS decroissantes
    L   <- L[, ordre, drop = FALSE]
    Phi <- Phi[ordre, ordre, drop = FALSE]
    colnames(L) <- colnames(Phi) <- rownames(Phi) <-
      paste0(prefixe, seq_len(ncol(L)))
  }

  # Variance expliquee, conventions psych (pattern au carre)
  SS <- colSums(L^2)
  Vacc <- rbind("SS loadings"    = SS,
                "Proportion Var" = SS / nrow(L),
                "Cumulative Var" = cumsum(SS) / nrow(L))

  structure(list(
    loadings     = structure(L, class = "loadings"),
    Phi          = Phi,
    communality  = h2,
    uniquenesses = u2,
    complexity   = com,
    Vaccounted   = Vacc,
    fit_indices  = lavaan::fitMeasures(
      fit, c("chisq.scaled", "df", "cfi.robust", "tli.robust",
             "rmsea.robust", "srmr")),
    fn = "fa", factors = ncol(L), Call = match.call()
  ), class = c("psych", "fa"))
}

# 2. Tableau kable, mise en forme AFE ------------------------------------
#    Charges < cut masquees, items tries par facteur dominant.

tableau_charges <- function(x, cut = 0.30, digits = 2, sort = TRUE) {
  L   <- unclass(x$loadings)
  dom <- apply(abs(L), 1, which.max)
  ord <- if (sort) order(dom, -apply(abs(L), 1, max)) else seq_len(nrow(L))

  M <- round(L[ord, , drop = FALSE], digits)
  M[abs(M) < cut] <- NA
  out <- data.frame(Item = rownames(L)[ord], M, check.names = FALSE)
  out$h2  <- round(x$communality[ord], digits)
  out$u2  <- round(x$uniquenesses[ord], digits)
  out$com <- round(x$complexity[ord], 1)
  rownames(out) <- NULL
  out
}

# 3. Comparaison AFE / ESEM item par item --------------------------------

comparer_afe_esem <- function(fa_obj, esem_obj, digits = 3) {
  La <- unclass(fa_obj$loadings)
  Le <- unclass(esem_obj$loadings)
  stopifnot(nrow(La) == nrow(Le), ncol(La) == ncol(Le))

  data.frame(
    Item         = rownames(La),
    Facteur_AFE  = colnames(La)[apply(abs(La), 1, which.max)],
    Charge_AFE   = round(apply(abs(La), 1, max), digits),
    Facteur_ESEM = colnames(Le)[apply(abs(Le), 1, which.max)],
    Charge_ESEM  = round(apply(abs(Le), 1, max), digits),
    Ecart        = round(apply(abs(La), 1, max) - apply(abs(Le), 1, max), digits),
    Meme_facteur = apply(abs(La), 1, which.max) == apply(abs(Le), 1, which.max),
    row.names    = NULL
  )
}

# 4. Congruence de Tucker facteur par facteur ----------------------------

congruence_afe_esem <- function(fa_obj, esem_obj, digits = 3) {
  C <- psych::factor.congruence(unclass(fa_obj$loadings),
                                unclass(esem_obj$loadings))
  data.frame(
    Facteur    = rownames(C),
    Congruence = round(diag(C), digits),
    Verdict    = cut(abs(diag(C)), c(-Inf, .85, .95, Inf),
                     labels = c("faible", "acceptable", "identique")),
    row.names  = NULL
  )
}

# 5. Correlations entre facteurs (Phi) -----------------------------------

tableau_phi <- function(x, digits = 2) {
  P <- round(x$Phi, digits)
  P[upper.tri(P)] <- NA
  data.frame(Facteur = rownames(P), P, check.names = FALSE, row.names = NULL)
}

# 6. Variance expliquee, format psych ------------------------------------

tableau_variance <- function(x, digits = 3) {
  V <- round(x$Vaccounted, digits)
  data.frame(Indicateur = rownames(V), V, check.names = FALSE, row.names = NULL)
}

# 7. Ajustement : une seule fois par MODELE, pas par rotation ------------
#    (la rotation ne change pas l'ajustement : meme chi2, meme CFI, meme RMSEA)

tableau_ajustement <- function(..., noms = NULL) {
  fits <- list(...)
  if (is.null(noms)) noms <- paste0("Modele ", seq_along(fits))
  M <- t(sapply(fits, function(f) lavaan::fitMeasures(
    f, c("npar", "chisq.scaled", "df", "pvalue.scaled",
         "cfi.robust", "tli.robust", "rmsea.robust", "srmr"))))
  data.frame(Modele = noms, round(M, 3), check.names = FALSE, row.names = NULL)
}
