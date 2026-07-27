# Cluster analysis — JDMA Démarches (emotional profile)
*Features: sat, revul, conf, disill  ·  44 démarches (≥30 verbatims)  ·  standardised*

## Step 1 — Deduplication
- Raw JDMA rows: 164,138  ·  Rows with démarche label: 8,551
- Réseau-matched verbatims retained: 6,226
- Dropped (no réseau match): 1,883

## Step 3 — Aggregation
- 44 démarches retained (≥30 verbatims)  ·  5,517 verbatims  ·  72 démarches excluded

## Step 5 — K-selection
- Silhouette optimum: k=2
- GMM BIC optimum:    k=8
- Gap statistic:      k=8
- Chosen k: 2  ·  Fitted solutions: k ∈ [2, 3]

## Step 6 — Solutions
- k=2: silhouette=0.3979 (scaled) / 0.4379 (unscaled)  ARI(scaled vs unscaled)=0.662
- k=3: silhouette=0.3757 (scaled) / 0.3695 (unscaled)  ARI(scaled vs unscaled)=0.575

## Step 7 — Cluster profiles (chosen k=2)
- C1 (Satisfied):  sat=0.224  revul=0.207  conf=0.116  disill=0.233  (n=21 dem, 2,995 verb)
- C2 (Revolted \& Disillusioned):  sat=0.096  revul=0.363  conf=0.212  disill=0.431  (n=23 dem, 2,522 verb)

## Bootstrap stability (chosen k=2)
- Mean ARI=0.617
  C1: mean Jaccard=0.792  [PATTERN]
  C2: mean Jaccard=0.812  [PATTERN]

## Outputs
- Figures: radar_k*.png, fig_kselection.png, fig_bootstrap.png
- Tables:  demarches_cluster_assignment.xlsx, table_profiles_k2.tex