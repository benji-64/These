# Cluster Analysis Summary — JDMA Démarches
*Factors: sat, revul, conf, disill  ·  75 démarches (≥30 verbatims)  ·  z-scored*
*Coverage: ~7.7% of total rows — only verbatims with a filled "Démarches saisies par usager"*

## Validated result: k=2 valence partition

The clearest, most robust result is a **binary valence partition** separating démarches by
the overall emotional tone of citizen feedback.

- **Silhouette k=2 = 0.439** — the strongest internal separation across all k.
- **Bootstrap (k=2): mean ARI = 0.863**;
  minimum per-cluster Jaccard = 0.918 — inspect Bootstrap_stability for verdicts.
- Three algorithms (K-Means, Ward, GMM) compared; see k-selection table for convergence.
- See Demarches_assigned for the full list of démarches in each cluster.

## Exploratory result: k=4 refinement (conditional)

A k=4 solution subdivides the dissatisfied branch and is exploratory, not confirmed.

- **Silhouette k=4 = 0.340  ⚠ weak.** Clusters may sit on a gradient rather than distinct modes.
- **Bootstrap (k=4): mean ARI = 0.762**; minimum Jaccard = 0.789.
  Inspect per-cluster Jaccard in Table Bootstrap_stability to check which clusters survive.
- GMM BIC minimum is at k=2; gap statistic at k=5.
  Convergence across criteria is only partial.
- Cluster map (k=4):
  - **C3 — Satisfied:** highest sat, lowest revul/disill.
  - **C4 — Grievance + distress:** high revul + disill AND high conf.
    Hypothesis: procedural opacity / complexity burden.
  - **C2 — Grievance, no distress:** high revul + disill, low conf.
    Hypothesis: perceived unfairness / injustice, navigable process but felt unjust.
  - **C1 — Mild negative:** moderate revul + disill, lowest grievance scores.
    ⚠ Risk: this cluster may be a continuum artefact (mixed démarches averaged to mild).

## C4 vs C2: the headline contrast

If the distress vs non-distress grievance distinction holds, it is the headline finding.
**Verdict:** see Table External_validity — test whether C4 maps to
Info/Explication and Simplicité/Complexité burden (Négatif rates) and C2 maps
to higher ecoeure/desillusion tag share. If this test fails, the k=4
refinement should collapse to k=2.

## Coverage caveat (mandatory)

Only ~7.7% of verbatims have a filled démarche label. The 75 retained démarches represent
administrative procedures for which enough self-identified feedback exists. Results cannot
be generalised to unlabelled verbatims or to typologies as a whole.

## Ecological caveat (mandatory)

Verbatim counts per cluster are the **sum of verbatims belonging to assigned démarches**,
not the proportion of citizens with that sentiment. High-dispersion démarches contribute
their MEAN to the clustering — see Fig 3 for bimodality enrichment by cluster.

## Reliability

Re-clustering on ≥50 and ≥100 thresholds, and weighting by √n, reported in
Table Reliability_sensitivity. Interpret ARI < 0.7 as instability of fine structure.

## Bottom line

**Adopt k=2 as the published result.** Report k=4 as an exploratory decomposition,
flagging (a) the silhouette value, (b) any Jaccard < 0.60 clusters as provisional, and
(c) the coverage and ecological-fallacy caveats.