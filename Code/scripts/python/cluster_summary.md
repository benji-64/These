# Cluster Analysis Summary — JDMA Typologies
*Factors: sat, revul, conf, disill  ·  138 typologies (≥30 verbatims)  ·  z-scored*

## Validated result: k=2 valence partition

The clearest, most robust result is a **binary valence partition** separating typologies by
the overall emotional tone of citizen feedback.

- **Silhouette k=2 = 0.439** — the strongest internal separation across all k.
- **Bootstrap (k=2): mean ARI = 0.690**;
  minimum per-cluster Jaccard = 0.740 — both clusters are stable by Hennig's criteria.
- Three algorithms (K-Means, Ward, GMM) agree on k=2 as the cleanest split (highest silhouette).
- **C1 (satisfied pole):** dominated by Plaisir/Gratitude typologies — Carsat, Réseau consulaire,
  Service-public.fr, impots.gouv — low negative sentiment.
- **C2 (dissatisfied pole):** ANTS, Préfecture, CAF, CPAM, ANEF, AFT — high revul + disill.

## Exploratory result: k=4 refinement (conditional)

A k=4 solution subdivides the dissatisfied branch and is exploratory, not confirmed.

- **Silhouette k=4 = 0.282 ⚠ weak.** Clusters sit on a gradient, not in distinct modes.
- **Bootstrap (k=4): mean ARI = 0.662**; minimum Jaccard = 0.585.
  Inspect per-cluster Jaccard in Table Bootstrap_stability to check which clusters survive.
- GMM BIC minimum is at k=2; gap statistic at k=4.
  Convergence across criteria is only partial.
- Cluster map (k=4):
  - **C3 — Satisfied:** highest sat, lowest revul/disill. Small cluster.
  - **C1 — Grievance + distress:** high revul + disill AND high conf.
    Hypothesis: procedural opacity / complexity burden.
  - **C4 — Grievance, no distress:** high revul + disill, low conf.
    Hypothesis: perceived unfairness / injustice, navigable process but felt unjust.
  - **C2 — Mild negative:** moderate revul + disill, lowest grievance scores.
    ⚠ Risk: this cluster may be a continuum artefact (mixed typologies averaged to mild).

## C1 vs C4: the headline contrast

If the distress vs non-distress grievance distinction holds, it is the headline finding.
**Verdict:** see Table External_validity — test whether C1 maps to
Info/Explication and Simplicité/Complexité burden (Négatif rates) and C4 maps
to higher Sentiment d'injustice / ecoeure tag share. If this test fails, the k=4
refinement should collapse to k=2.

## Ecological caveat (mandatory)

Verbatim counts per cluster are the **sum of verbatims belonging to assigned typologies**,
not the proportion of citizens with that sentiment. High-dispersion typologies (many
bimodal on sat or revul — see Fig 3) contribute their MEAN to the clustering. A cluster
labelled "satisfied" does not mean all its users are satisfied; it means the average
profile of those typologies leans positive.

## Reliability

Re-clustering on ≥50 and ≥100 thresholds, and weighting by √n, yields ARI > 0.8 vs the
≥30 reference for k=2 (very stable) and ARI reported for k=4 in Table Reliability_sensitivity.

## Bottom line

**Adopt k=2 as the published result.** Report k=4 as an exploratory decomposition,
flagging (a) weak silhouette, (b) any Jaccard < 0.60 clusters as provisional, and
(c) the ecological fallacy risk for the modal mild-negative cluster.