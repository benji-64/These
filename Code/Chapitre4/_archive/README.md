# Archive — Chapitre 4

Contenu déplacé hors de la racine le 10 août 2026. Rien n'a été supprimé ici :
ces fichiers sont conservés pour la traçabilité, mais ne sont plus dans la
chaîne d'analyse active.

## Filiation des trois générations d'AFE

| Génération | Script | Date | Statut |
|---|---|---|---|
| v1 initiale | `afe_v1_initiale/efa_emotions41.qmd` | 6 août, 09h40 | superseded |
| v2 Howard + ESEM | `afe_v2_howard/efa_emotions41_howard.qmd` | 6 août, 19h11 | superseded |
| v3 courante | `../EFA_emotions.qmd` | 9 août, 16h55 | **active** |

### Point d'attention

v1 et v3 écrivent toutes deux dans `../sorties_efa/`. Le contenu actuel de ce
dossier provient donc du dernier run de v3 (9 août), qui a écrasé les sorties
de v1. Les fichiers de v1 conservés ici sont le script et le HTML rendu, pas
ses sorties CSV — celles-ci sont perdues. Le HTML `efa_emotions41.html` reste
le seul témoin des résultats de v1.

v2 (Howard) écrivait dans son propre dossier `sorties_efa_howard/`, intégralement
conservé ici. Il contient la réplication ESEM (`esem_*.csv`, `replication_*.csv`,
`replication_congruence.csv`) — à récupérer si une annexe de robustesse
la mobilise.

## Détail des dossiers

- **`afe_v1_initiale/`** — première boucle de purification AFE.
- **`afe_v2_howard/`** — variante suivant Howard (2016), avec réplication ESEM
  sur échantillon indépendant. Contient aussi `esem_comme_afe.R`,
  `efa_k5_c40.rds` (solution k=5, cut 0,40) et `journal_purification.csv`
  du 7 août — aucun script actif ne les référence.
- **`bak/`** — sauvegardes `.qmd.bak` antérieures à l'ajout du volet robustesse
  (plafond k=8).
- **`figures_racine_obsoletes/`** — figures produites à la racine avant que
  `correlations_emotions.qmd` n'écrive dans `sorties_correlations/`.
  Remplacées par `sorties_correlations/heatmap_correlations_brutes.png` et
  `sorties_correlations/nuage_conditionnement.png`.

## Supprimé le 10 août (non archivé)

- `correlations_emotions_cache/` et `comparaison_matrices_cache/` (259 Mo) —
  caches Quarto, régénérés au prochain rendu.
- `emotions41_livraison.tar.gz` (17 Mo) — archive du dossier déjà décompressé ;
  contenu vérifié identique par hachage.
- `verbatims.csv` (91 Mo) — conservé sous forme compressée
  (`verbatims.csv.gz`, décompression vérifiée identique). L'inférence GPU
  qui le consommait via `run.sh` est terminée.
- `emotions41_livraison/emotions41_full.csv` (52 Mo) — mêmes 160 963 lignes et
  mêmes valeurs que `emotions41_travail.csv`, qui y ajoute
  `date_publication`, `n_car` et `tronque`. Le manifeste, `run_config.json`
  et les logs de shards sont conservés pour la provenance.
