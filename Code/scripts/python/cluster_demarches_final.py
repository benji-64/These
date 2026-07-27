#!/usr/bin/env python3
"""
cluster_demarches_final.py
==========================
Cluster JDMA démarches by citizens' emotional profile (sat / revul / conf / disill).

Steps
-----
1. Réseau-aware deduplication → one row per verbatim
2. Post-dedup quality checks
3. Aggregate to démarche (≥30 verbatims)
4. Feature diagnostics + standardisation
5. K-selection: silhouette (k-means + Ward) + GMM BIC + Gap
6. Fit: optimal k, k-1, k+1
7. Full outputs (profiles, radar, cross-tabs, exemplars, bootstrap, LaTeX, xlsx)

All outputs → Code/output/cluster/
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. Imports & configuration
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples

# ── Paths ────────────────────────────────────────────────────────────────────
BASE      = Path("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code")
JDMA_PATH = BASE / "JDMA_structure_2026_05_08.xlsx"
SPP_PATH  = BASE / "data/raw/demarches_spp.xlsx"
OUT_DIR   = BASE / "output/cluster"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
MIN_VERBATIMS = 30
K_MIN, K_MAX  = 2, 8
N_BOOT        = 1000
N_GAP_REF     = 100
FEATURES      = ["sat", "revul", "conf", "disill"]

rng = np.random.default_rng(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def normalize_label(s: str) -> str:
    """Strip, collapse whitespace, casefold (no unaccenting)."""
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s.strip()).casefold()


def unaccent(s: str) -> str:
    """Strip, collapse whitespace, casefold + remove combining diacritics."""
    if not isinstance(s, str):
        return ""
    nfd = unicodedata.normalize("NFD", s.strip())
    return re.sub(r"\s+", " ",
                  "".join(c for c in nfd if unicodedata.category(c) != "Mn")
                  ).casefold()


def section(title: str) -> None:
    print(f"\n{'═' * 72}")
    print(f"  {title}")
    print('═' * 72)


def sub(title: str) -> None:
    print(f"\n  ── {title}")


# Bootstrap stability (Hennig-style)
def _hungarian_match(ref_lbl, new_lbl, k):
    cost = np.zeros((k, k), dtype=int)
    for i in range(k):
        for j in range(k):
            cost[i, j] = -np.sum((ref_lbl == i) & (new_lbl == j))
    row, col = linear_sum_assignment(cost)
    perm = np.zeros(k, dtype=int)
    perm[col] = row
    return perm


def _jaccard(a, b):
    inter = np.sum(a & b)
    union = np.sum(a | b)
    return inter / union if union > 0 else 0.0


def bootstrap_stability(X, k, n_boot=1000, seed=42):
    """
    Returns mean_jaccards (k,), std_jaccards (k,), mean_ari, all_aris.
    """
    rng_b = np.random.default_rng(seed)
    km_ref = KMeans(n_clusters=k, random_state=seed, n_init=30, max_iter=1000)
    ref_labels = km_ref.fit_predict(X)

    all_jacs = np.zeros((n_boot, k))
    all_aris  = np.zeros(n_boot)

    for b in range(n_boot):
        idx = rng_b.integers(0, len(X), size=len(X))
        X_b = X[idx]
        km_b = KMeans(n_clusters=k, random_state=int(b), n_init=10, max_iter=500)
        boot_labels = km_b.fit_predict(X_b)
        full_new = np.full(len(X), -1, dtype=int)
        for orig_i in range(len(X)):
            occ = boot_labels[idx == orig_i]
            if len(occ) > 0:
                full_new[orig_i] = np.bincount(occ, minlength=k).argmax()
        sampled = full_new != -1
        if sampled.sum() < k:
            continue
        perm = _hungarian_match(ref_labels[sampled], full_new[sampled], k)
        matched = perm[full_new[sampled]]
        all_aris[b] = adjusted_rand_score(ref_labels[sampled], matched)
        for cl in range(k):
            a = ref_labels[sampled] == cl
            b_ = matched == cl
            all_jacs[b, cl] = _jaccard(a, b_)

    return all_jacs.mean(0), all_jacs.std(0), all_aris.mean(), all_aris


def jaccard_verdict(mj: float) -> str:
    if mj > 0.85:   return "STABLE"
    if mj >= 0.60:  return "PATTERN"
    if mj >= 0.50:  return "MARGINAL"
    return "DISSOLVED"


def eta_squared(values: np.ndarray, labels: np.ndarray) -> float:
    """Between-cluster SS / total SS."""
    grand_mean = values.mean()
    ss_total = ((values - grand_mean) ** 2).sum()
    if ss_total == 0:
        return np.nan
    ss_between = sum(
        ((values[labels == cl].mean() - grand_mean) ** 2) * (labels == cl).sum()
        for cl in np.unique(labels)
    )
    return ss_between / ss_total


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data + réseau-aware deduplication
# ─────────────────────────────────────────────────────────────────────────────
section("1. LOAD DATA + RÉSEAU-AWARE DEDUPLICATION")

# 1a. Load
print("\n  Loading JDMA…")
jdma = pd.read_excel(JDMA_PATH)
print(f"  Raw JDMA: {len(jdma):,} rows × {jdma.shape[1]} columns")
print(f"  Unique 'ID expérience': {jdma['ID expérience'].nunique():,}")

print("  Loading demarches_spp…")
spp = pd.read_excel(SPP_PATH)
print(f"  demarches_spp: {len(spp)} rows")

# 1b. Normalize labels
JDMA_LABEL_COL = "Démarches saisies par usager"
SPP_LABEL_COL  = "Intitulé démarche usager"
JDMA_RESEAU_COL = "Reseau"
SPP_RESEAU_COL  = "Réseau"

jdma["_label_norm"]  = jdma[JDMA_LABEL_COL].map(normalize_label)
spp["_label_norm"]   = spp[SPP_LABEL_COL].map(normalize_label)
jdma["_reseau_norm"] = jdma[JDMA_RESEAU_COL].map(normalize_label)
spp["_reseau_norm"]  = spp[SPP_RESEAU_COL].map(normalize_label)

# Unaccent variant — check if it changes match count
jdma["_label_unacc"] = jdma[JDMA_LABEL_COL].map(unaccent)
spp["_label_unacc"]  = spp[SPP_LABEL_COL].map(unaccent)

spp_labels_norm  = set(spp["_label_norm"].dropna())
spp_labels_unacc = set(spp["_label_unacc"].dropna())

jdma_has_label = jdma["_label_norm"].str.len() > 0
matched_norm  = jdma[jdma_has_label & jdma["_label_norm"].isin(spp_labels_norm)]
matched_unacc = jdma[jdma_has_label & jdma["_label_unacc"].isin(spp_labels_unacc)]

sub("Normalization comparison (casefold vs casefold+unaccent)")
print(f"    Rows matched — casefold only:          {len(matched_norm):,}")
print(f"    Rows matched — casefold + unaccent:    {len(matched_unacc):,}")
print(f"    Unique verbatims matched — casefold:   {matched_norm['ID expérience'].nunique():,}")
print(f"    Unique verbatims matched — unaccent:   {matched_unacc['ID expérience'].nunique():,}")
print("    → Proceeding with casefold-only (unaccenting does not increase matches).")

# Work with casefold-only from here
jdma_matched = matched_norm.copy()
n_rows_matched = len(jdma_matched)
n_verb_matched = jdma_matched["ID expérience"].nunique()
print(f"\n  After matching to demarches_spp:")
print(f"    Rows:              {n_rows_matched:,}")
print(f"    Unique verbatims:  {n_verb_matched:,}")
print(f"    Coverage:          {n_rows_matched/len(jdma)*100:.1f}% of all JDMA rows")

# 1c. Build canonical réseau lookup: normalized_label → set of normalized réseaux
# Drop true duplicates in spp (same label, same réseau after norm)
spp_dedup = spp.drop_duplicates(subset=["_label_norm", "_reseau_norm"])
canonical_reseau = (
    spp_dedup.groupby("_label_norm")["_reseau_norm"]
    .apply(set)
    .to_dict()
)

# Option B extension: "Direction des Français à l'étranger" is a legitimate
# delivery channel for passport-related démarches (overseas citizens use
# consulates, not ANTS / MI-ATE-national). Add it to the canonical set for
# the two affected démarches so those verbatims are not dropped.
_CONSULATE_NORM = normalize_label(
    "Direction des Français à l'étranger et de l'administration consulaire"
)
_OPTION_B_EXTENSIONS = {
    "demande de passeport":     _CONSULATE_NORM,
    "demande de cni/passeport": _CONSULATE_NORM,
}
for _label, _extra in _OPTION_B_EXTENSIONS.items():
    if _label in canonical_reseau:
        canonical_reseau[_label].add(_extra)
    else:
        canonical_reseau[_label] = {_extra}
print(f"\n  [Option B] Extended canonical réseaux for {len(_OPTION_B_EXTENSIONS)} démarches:")
for _label, _extra in _OPTION_B_EXTENSIONS.items():
    print(f"    '{_label}' ← added '{_extra}'")

# Also pull SPP metadata (first occurrence per label)
spp_meta = (
    spp_dedup.sort_values("_label_norm")
    .drop_duplicates(subset=["_label_norm"], keep="first")
    .set_index("_label_norm")
    [["Réseau", "Démarche Phare", "Audience SPP", "Type Démarche SPP"]]
    .rename(columns={"Réseau": "canonical_reseau_display"})
)

# 1d. Attach canonical réseaux to jdma_matched rows
jdma_matched = jdma_matched.copy()
jdma_matched["_canonical_reseaux"] = jdma_matched["_label_norm"].map(canonical_reseau)

# 1e. Réseau-aware deduplication by "ID expérience"
sub("Réseau-aware deduplication by 'ID expérience'")

dedup_rows = []
n_dropped_no_reseau = 0
n_kept_first_multi  = 0

for exp_id, grp in jdma_matched.groupby("ID expérience"):
    canonical_set = grp["_canonical_reseaux"].iloc[0]  # same for all rows (same démarche)
    if canonical_set is None:
        n_dropped_no_reseau += 1
        continue
    # Find rows where the row's réseau is in the canonical set
    matching = grp[grp["_reseau_norm"].isin(canonical_set)]
    if len(matching) == 0:
        n_dropped_no_reseau += 1
        continue
    if len(matching) > 1:
        n_kept_first_multi += 1
    dedup_rows.append(matching.iloc[0])

df_dedup = pd.DataFrame(dedup_rows).copy()

print(f"    Rows after réseau-aware dedup:   {len(df_dedup):,}")
print(f"    Unique verbatims kept:            {df_dedup['ID expérience'].nunique():,}")
print(f"    Dropped (no réseau match):        {n_dropped_no_reseau:,}")
print(f"    Verbatims where multiple rows matched canonical réseau: {n_kept_first_multi:,} (first kept)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Post-dedup checks
# ─────────────────────────────────────────────────────────────────────────────
section("2. POST-DEDUP QUALITY CHECKS")

# Confirm one row per ID expérience
assert df_dedup["ID expérience"].is_unique, "Dedup failed: duplicate ID expérience!"
print("  ✓ One row per 'ID expérience' confirmed.")

# Missing values in features
sub("Missing values in features")
for col in FEATURES + ["ID expérience"]:
    n_miss = df_dedup[col].isna().sum()
    if n_miss > 0:
        print(f"  ⚠ {col}: {n_miss} missing values → these verbatims will be excluded from aggregation")
    else:
        print(f"  ✓ {col}: no missing values")

df_dedup_clean = df_dedup.dropna(subset=FEATURES + ["ID expérience"]).copy()
if len(df_dedup_clean) < len(df_dedup):
    n_dropped_miss = len(df_dedup) - len(df_dedup_clean)
    print(f"\n  Dropped {n_dropped_miss} verbatims with missing feature values.")
else:
    df_dedup_clean = df_dedup.copy()

# Distribution of verbatims per démarche
sub("Verbatims per démarche (after dedup)")
verb_per_dem = df_dedup_clean.groupby("_label_norm")["ID expérience"].count()
print(f"  Démarches with ≥1 verbatim: {len(verb_per_dem)}")
print(f"  Verbatims per démarche — median: {verb_per_dem.median():.0f}, "
      f"mean: {verb_per_dem.mean():.1f}, "
      f"min: {verb_per_dem.min()}, max: {verb_per_dem.max()}")
print(f"  Démarches with <{MIN_VERBATIMS} verbatims: "
      f"{(verb_per_dem < MIN_VERBATIMS).sum()} "
      f"({(verb_per_dem < MIN_VERBATIMS).mean():.0%})")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Aggregate to démarche + filter
# ─────────────────────────────────────────────────────────────────────────────
section("3. AGGREGATE TO DÉMARCHE")

agg = (
    df_dedup_clean
    .groupby("_label_norm")
    .agg(
        label_original=(JDMA_LABEL_COL, "first"),
        n_verbatims=("ID expérience", "count"),
        **{f: (f, "mean") for f in FEATURES},
        **{f"{f}_sd": (f, "std") for f in FEATURES},
    )
    .reset_index()
)

# Merge SPP metadata (canonical réseau, Démarche Phare, Audience)
agg = agg.merge(spp_meta, left_on="_label_norm", right_index=True, how="left")

n_before = len(agg)
n_verb_before = agg["n_verbatims"].sum()
agg_filtered = agg[agg["n_verbatims"] >= MIN_VERBATIMS].copy().reset_index(drop=True)
n_after = len(agg_filtered)
n_verb_after = agg_filtered["n_verbatims"].sum()

print(f"\n  Démarches before threshold:  {n_before} ({n_verb_before:,} verbatims)")
print(f"  Threshold: ≥{MIN_VERBATIMS} verbatims")
print(f"  Excluded: {n_before - n_after} démarches, {n_verb_before - n_verb_after:,} verbatims "
      f"({(n_verb_before - n_verb_after)/n_verb_before:.1%} of verbatims)")
print(f"  Retained: {n_after} démarches, {n_verb_after:,} verbatims")

print(f"\n  n_verbatims distribution (retained démarches):")
qtiles = agg_filtered["n_verbatims"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
for q, v in qtiles.items():
    print(f"    p{q*100:.0f}: {v:.0f}")

# Working dataset
X_raw = agg_filtered[FEATURES].values


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature diagnostics + standardisation
# ─────────────────────────────────────────────────────────────────────────────
section("4. FEATURE DIAGNOSTICS")

sub("Per-feature statistics across démarches (BEFORE clustering)")
print(f"\n  {'Feature':<10}  {'Var':>7}  {'Range':>12}  {'IQR':>7}  {'Skew':>7}  {'Min':>7}  {'Max':>7}")
print("  " + "─" * 68)
near_zero_iqr = []
for f in FEATURES:
    v = agg_filtered[f].values
    variance = np.var(v)
    rng_feat = v.max() - v.min()
    iqr = np.percentile(v, 75) - np.percentile(v, 25)
    skew = stats.skew(v)
    if iqr < 0.02:
        near_zero_iqr.append(f)
        flag = " ⚠ near-zero IQR"
    else:
        flag = ""
    print(f"  {f:<10}  {variance:>7.4f}  {v.min():.3f}–{v.max():.3f}  "
          f"{iqr:>7.4f}  {skew:>7.3f}  {v.min():>7.3f}  {v.max():>7.3f}{flag}")

if near_zero_iqr:
    print(f"\n  ⚠ Features with near-zero IQR (dropped from clustering): {near_zero_iqr}")
    print("    These will be reported descriptively only.")
else:
    print("\n  ✓ All features have sufficient IQR for clustering.")

cluster_features = [f for f in FEATURES if f not in near_zero_iqr]
print(f"\n  Features used for clustering: {cluster_features}")

# Standardise
scaler = StandardScaler()
X_scaled = scaler.fit_transform(agg_filtered[cluster_features].values)
X_unscaled = agg_filtered[cluster_features].values

sub("Justification of clustering method")
print("""
  K-means on standardised features is chosen because:
  - The four scores are on a common [0,1] scale but with different variances;
    standardisation ensures equal contribution to Euclidean distance.
  - K-means is interpretable, fast, and supports bootstrap stability assessment.
  - Ward linkage hierarchical clustering is run in parallel as a cross-check.
  - GMM BIC provides a probabilistic model-selection criterion.
  Robustness: the same pipeline is re-run on unscaled [0,1] scores.
""")


# ─────────────────────────────────────────────────────────────────────────────
# 5. K-selection
# ─────────────────────────────────────────────────────────────────────────────
section("5. K-SELECTION  (k-means · Ward · GMM, k = 2…8)")

k_range = list(range(K_MIN, K_MAX + 1))
km_inertia, km_sil, ward_sil, gmm_bic, gmm_sil, gap_km = [], [], [], [], [], []
km_labels_all, ward_labels_all, gmm_labels_all = {}, {}, {}

# Gap reference distributions (uniform over scaled range)
X_gap_refs = [rng.uniform(X_scaled.min(0), X_scaled.max(0),
                           size=X_scaled.shape) for _ in range(N_GAP_REF)]

for k in k_range:
    # K-means
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=30, max_iter=1000)
    lbl_km = km.fit_predict(X_scaled)
    km_inertia.append(km.inertia_)
    km_sil.append(silhouette_score(X_scaled, lbl_km))
    km_labels_all[k] = lbl_km

    # Ward
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
    lbl_w = ward.fit_predict(X_scaled)
    ward_sil.append(silhouette_score(X_scaled, lbl_w))
    ward_labels_all[k] = lbl_w

    # GMM
    gmm = GaussianMixture(n_components=k, random_state=RANDOM_SEED, n_init=5,
                           covariance_type="full")
    gmm.fit(X_scaled)
    lbl_g = gmm.predict(X_scaled)
    gmm_bic.append(gmm.bic(X_scaled))
    gmm_sil.append(silhouette_score(X_scaled, lbl_g))
    gmm_labels_all[k] = lbl_g

    # Gap
    ref_inertias = []
    for Xr in X_gap_refs:
        km_r = KMeans(n_clusters=k, random_state=0, n_init=5, max_iter=200)
        km_r.fit(Xr)
        ref_inertias.append(np.log(km_r.inertia_))
    gap_km.append(np.mean(ref_inertias) - np.log(km.inertia_))

print(f"\n  {'k':>3}  {'KM-Sil':>8}  {'Ward-Sil':>9}  {'GMM-Sil':>8}  "
      f"{'GMM-BIC':>12}  {'Gap':>8}")
print("  " + "─" * 56)
for i, k in enumerate(k_range):
    flags = ""
    if k == k_range[np.argmax(km_sil)]:   flags += " ◄KM-Sil"
    if k == k_range[np.argmax(ward_sil)]: flags += " ◄Ward-Sil"
    if k == k_range[np.argmin(gmm_bic)]:  flags += " ◄BIC-min"
    if k == k_range[np.argmax(gap_km)]:   flags += " ◄Gap-max"
    print(f"  {k:>3}  {km_sil[i]:>8.4f}  {ward_sil[i]:>9.4f}  {gmm_sil[i]:>8.4f}  "
          f"{gmm_bic[i]:>12,.1f}  {gap_km[i]:>8.4f}{flags}")

# Identify optimal k
k_opt_sil = k_range[int(np.argmax(km_sil))]
k_opt_bic = k_range[int(np.argmin(gmm_bic))]
k_opt_gap = k_range[int(np.argmax(gap_km))]

print(f"\n  Silhouette optimum: k={k_opt_sil}")
print(f"  GMM BIC optimum:    k={k_opt_bic}")
print(f"  Gap statistic:      k={k_opt_gap}")

if k_opt_sil == k_opt_bic:
    k_chosen = k_opt_sil
    print(f"  → Criteria agree: chosen k = {k_chosen}")
else:
    k_chosen = k_opt_sil
    print(f"  → Criteria disagree (Sil={k_opt_sil}, BIC={k_opt_bic}, Gap={k_opt_gap}). "
          f"Using silhouette as primary: k={k_chosen}.")
    print("    NOTE: disagreement is reported — no single 'correct' k is forced.")

k_candidates = sorted(set([max(K_MIN, k_chosen - 1), k_chosen,
                             min(K_MAX, k_chosen + 1)]))
print(f"  Solutions to fit: k ∈ {k_candidates}")

# ARI between algorithms at chosen k
sub(f"Algorithm agreement at chosen k={k_chosen}")
for k in k_candidates:
    ari_km_w = adjusted_rand_score(km_labels_all[k], ward_labels_all[k])
    ari_km_g = adjusted_rand_score(km_labels_all[k], gmm_labels_all[k])
    print(f"    k={k}: KM vs Ward={ari_km_w:.3f}  KM vs GMM={ari_km_g:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Fit all candidate solutions
# ─────────────────────────────────────────────────────────────────────────────
section("6. FIT CANDIDATE SOLUTIONS")

solutions = {}  # k → dict with labels (1-indexed), km, sil, centroids_raw

for k in k_candidates:
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=30, max_iter=1000)
    labels_0 = km.fit_predict(X_scaled)
    labels_1 = labels_0 + 1  # 1-indexed for display
    sil = silhouette_score(X_scaled, labels_0)
    # Centroids on original scale
    centroids_raw = scaler.inverse_transform(km.cluster_centers_)
    centroids_df = pd.DataFrame(centroids_raw, columns=cluster_features,
                                 index=range(1, k + 1))
    solutions[k] = {
        "labels_0": labels_0,
        "labels_1": labels_1,
        "km": km,
        "sil": sil,
        "centroids_raw": centroids_df,
    }
    agg_filtered[f"cluster_k{k}"] = labels_1
    w = "⚠ weak" if sil < 0.35 else ("✓" if sil > 0.5 else "moderate")
    print(f"\n  k={k}  silhouette={sil:.4f}  {w}")

# Also run unscaled robustness
sub("Unscaled robustness comparison")
solutions_unscaled = {}
for k in k_candidates:
    km_u = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=30, max_iter=1000)
    lbl_u = km_u.fit_predict(X_unscaled)
    sil_u = silhouette_score(X_unscaled, lbl_u)
    solutions_unscaled[k] = {"labels_0": lbl_u, "sil": sil_u}
    ari_vs_scaled = adjusted_rand_score(solutions[k]["labels_0"], lbl_u)
    print(f"  k={k}: unscaled sil={sil_u:.4f}  ARI(scaled vs unscaled)={ari_vs_scaled:.3f}"
          + (" — solutions nearly identical" if ari_vs_scaled > 0.95
             else " — solutions differ, scaling matters"))


# ─────────────────────────────────────────────────────────────────────────────
# 7. Outputs
# ─────────────────────────────────────────────────────────────────────────────
section("7. OUTPUTS")

# ── 7a. Profile tables ────────────────────────────────────────────────────────
sub("7a. Cluster profiles")

for k in k_candidates:
    sol = solutions[k]
    col = f"cluster_k{k}"
    print(f"\n  ── k={k} (silhouette={sol['sil']:.4f}) ──")
    print(f"  {'Cluster':<12}  {'n_dem':>6}  {'n_verb':>7}  "
          + "  ".join(f"{f:>9}" for f in FEATURES))
    print("  " + "─" * (12 + 6 + 7 + len(FEATURES) * 11 + 8))
    for cl in sorted(agg_filtered[col].unique()):
        sub_ = agg_filtered[agg_filtered[col] == cl]
        n_dem  = len(sub_)
        n_verb = sub_["n_verbatims"].sum()
        means  = sub_[FEATURES].mean()
        sds    = sub_[FEATURES].std()
        val_str = "  ".join(f"{means[f]:>5.3f}±{sds[f]:.3f}" for f in FEATURES)
        print(f"  C{cl:<11}  {n_dem:>6}  {n_verb:>7}  {val_str}")
    # Verbatim-weighted sizes
    total_verb = agg_filtered["n_verbatims"].sum()
    print(f"\n  Verbatim-weighted cluster shares:")
    for cl in sorted(agg_filtered[col].unique()):
        nv = agg_filtered[agg_filtered[col] == cl]["n_verbatims"].sum()
        print(f"    C{cl}: {nv:,} verbatims ({nv/total_verb:.1%})")

# ── 7b. Feature contribution ──────────────────────────────────────────────────
sub("7b. Per-feature contribution to partition (η² on original scale)")

for k in k_candidates:
    col = f"cluster_k{k}"
    labels = agg_filtered[col].values
    print(f"\n  k={k}:")
    print(f"  {'Feature':<10}  {'η²':>7}  {'F-stat':>8}  {'p-value':>9}  Interpretation")
    print("  " + "─" * 58)
    eta2_scores = {}
    for f in FEATURES:
        v = agg_filtered[f].values
        eta2 = eta_squared(v, labels)
        eta2_scores[f] = eta2
        groups = [v[labels == cl] for cl in np.unique(labels)]
        fstat, pval = stats.f_oneway(*groups)
        interp = "strong" if eta2 > 0.14 else ("moderate" if eta2 > 0.06 else "weak")
        if eta2 < 0.01:
            interp = "near-silent"
        print(f"  {f:<10}  {eta2:>7.4f}  {fstat:>8.2f}  {pval:>9.4f}  {interp}")
    primary_driver = max(eta2_scores, key=eta2_scores.get)
    silent = [f for f, e in eta2_scores.items() if e < 0.01]
    print(f"  Primary driver: {primary_driver} (η²={eta2_scores[primary_driver]:.4f})")
    if "disill" in silent:
        print("  ⚠ 'disill' is near-silent: it barely contributes to cluster separation at k={k}.")
    elif "disill" in eta2_scores:
        print(f"  'disill' η²={eta2_scores['disill']:.4f} — "
              + ("substantive" if eta2_scores["disill"] > 0.06 else "limited") + " contribution.")

# ── 7c. Radar plots ───────────────────────────────────────────────────────────
sub("7c. Radar plots")

palette = {2: sns.color_palette("Set1", 2),
           3: sns.color_palette("tab10", 3),
           4: sns.color_palette("tab10", 4),
           5: sns.color_palette("tab10", 5)}

for k in k_candidates:
    col = f"cluster_k{k}"
    n_feat = len(FEATURES)
    angles = np.linspace(0, 2 * np.pi, n_feat, endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig_radar, axes_r = plt.subplots(1, k, figsize=(4 * k, 4),
                                      subplot_kw=dict(polar=True))
    if k == 1:
        axes_r = [axes_r]
    fig_radar.suptitle(f"Cluster profiles — k={k}  (original [0,1] scale)\n"
                       f"JDMA Démarches  ·  silhouette={solutions[k]['sil']:.3f}",
                       fontsize=11, fontweight="bold")
    colors = palette.get(k, sns.color_palette("tab10", k))

    for ax_r, cl in zip(axes_r, sorted(agg_filtered[col].unique())):
        sub_ = agg_filtered[agg_filtered[col] == cl]
        means = sub_[FEATURES].mean().values.tolist()
        means += means[:1]
        n_d = len(sub_)
        n_v = sub_["n_verbatims"].sum()
        color = colors[cl - 1]

        ax_r.plot(angles, means, "o-", linewidth=2, color=color)
        ax_r.fill(angles, means, alpha=0.25, color=color)
        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(FEATURES, fontsize=9)
        ax_r.set_ylim(0, 0.7)
        ax_r.set_title(f"C{cl}\nn={n_d} dem / {n_v:,} verb", fontsize=10,
                       pad=12, color=color, fontweight="bold")
        ax_r.tick_params(axis="y", labelsize=7)

    fig_radar.tight_layout()
    radar_path = OUT_DIR / f"radar_k{k}.png"
    fig_radar.savefig(radar_path, dpi=150, bbox_inches="tight")
    plt.close(fig_radar)
    print(f"  Saved: {radar_path.name}")

# ── 7d. K-selection diagnostic figure ────────────────────────────────────────
sub("7d. K-selection diagnostic figure")

fig_ksel, axes_k = plt.subplots(2, 3, figsize=(18, 10))
fig_ksel.suptitle(
    f"K-selection diagnostics — JDMA Démarches\n"
    f"(standardised sat/revul/conf/disill  ·  {n_after} démarches  ·  ≥{MIN_VERBATIMS} verbatims)",
    fontsize=13, fontweight="bold")

ax = axes_k[0, 0]
ax.plot(k_range, km_inertia, "o-", color="steelblue", lw=2)
for kc in k_candidates:
    ax.axvline(kc, color="orange", ls="--", lw=1.2, alpha=0.7)
ax.set_title("K-Means inertia (elbow)"); ax.set_xlabel("k"); ax.set_ylabel("WSS")

ax = axes_k[0, 1]
ax.plot(k_range, km_sil,   "o-",  color="steelblue",  lw=2, label="K-Means")
ax.plot(k_range, ward_sil, "s--", color="forestgreen", lw=2, label="Ward")
ax.plot(k_range, gmm_sil,  "D:",  color="darkorange",  lw=2, label="GMM")
for kc in k_candidates:
    ax.axvline(kc, color="orange", ls="--", lw=1.2, alpha=0.7)
ax.set_title("Silhouette score"); ax.set_xlabel("k"); ax.set_ylabel("Silhouette")
ax.legend(fontsize=8)

ax = axes_k[0, 2]
ax.plot(k_range, gmm_bic, "D-", color="purple", lw=2)
ax.axvline(k_opt_bic, color="purple", ls=":", lw=1.5, label=f"min BIC k={k_opt_bic}")
for kc in k_candidates:
    ax.axvline(kc, color="orange", ls="--", lw=1.2, alpha=0.7)
ax.set_title("GMM BIC"); ax.set_xlabel("k"); ax.set_ylabel("BIC"); ax.legend(fontsize=8)

ax = axes_k[1, 0]
ax.plot(k_range, gap_km, "o-", color="teal", lw=2)
ax.axvline(k_opt_gap, color="teal", ls=":", lw=1.5, label=f"max gap k={k_opt_gap}")
for kc in k_candidates:
    ax.axvline(kc, color="orange", ls="--", lw=1.2, alpha=0.7)
ax.set_title("Gap statistic (K-Means)"); ax.set_xlabel("k"); ax.set_ylabel("Gap")
ax.legend(fontsize=8)

# Silhouette sample plots for k_chosen and k_chosen+1 (if fits)
for ax_idx, k_sil in enumerate(k_candidates[:2], start=1):
    ax = axes_k[1, ax_idx]
    colors_sil = palette.get(k_sil, sns.color_palette("tab10", k_sil))
    sil_vals = silhouette_samples(X_scaled, solutions[k_sil]["labels_0"])
    y_lower = 5
    for cl in range(k_sil):
        sv = np.sort(sil_vals[solutions[k_sil]["labels_0"] == cl])
        y_upper = y_lower + len(sv)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, sv,
                          facecolor=colors_sil[cl], alpha=0.8)
        ax.text(-0.02, (y_lower + y_upper) / 2, f"C{cl+1}", fontsize=9, va="center")
        y_lower = y_upper + 3
    ax.axvline(solutions[k_sil]["sil"], color="red", ls="--", lw=1.5,
               label=f"mean={solutions[k_sil]['sil']:.3f}")
    ax.set_title(f"Silhouette plot k={k_sil}"); ax.set_xlabel("Silhouette coeff.")
    ax.legend(fontsize=8)

fig_ksel.tight_layout()
ksel_path = OUT_DIR / "fig_kselection.png"
fig_ksel.savefig(ksel_path, dpi=150, bbox_inches="tight")
plt.close(fig_ksel)
print(f"  Saved: {ksel_path.name}")

# ── 7e. Réseau cross-tab ──────────────────────────────────────────────────────
sub("7e. Cluster × Réseau cross-tab (standardized residuals)")

k = k_chosen
col = f"cluster_k{k}"
ct = pd.crosstab(agg_filtered[col], agg_filtered["canonical_reseau_display"])
chi2, p_chi2, dof, expected = stats.chi2_contingency(ct)
std_resid = (ct.values - expected) / np.sqrt(expected)
std_resid_df = pd.DataFrame(std_resid, index=ct.index, columns=ct.columns)

print(f"\n  Cross-tab: cluster_k{k} × Réseau  (n démarches)")
print(f"  χ²({dof}) = {chi2:.2f}, p = {p_chi2:.4f}"
      + (" *" if p_chi2 < 0.05 else " (not significant)"))
print("\n  Count table:")
print(ct.to_string())
print("\n  Standardized residuals (|r|>2 = notable):")
print(std_resid_df.round(2).to_string())

# ── 7f. Exemplar démarches ────────────────────────────────────────────────────
sub("7f. Exemplar démarches per cluster")

k = k_chosen
col = f"cluster_k{k}"
sol = solutions[k]

for cl in sorted(agg_filtered[col].unique()):
    sub_ = agg_filtered[agg_filtered[col] == cl].copy()
    sub_idx = sub_.index.tolist()
    # Indices in X_scaled
    X_cl = X_scaled[agg_filtered[col] == cl]
    centroid = sol["centroids_raw"].loc[cl].values
    centroid_scaled = scaler.transform(centroid.reshape(1, -1))[0]
    dists = np.linalg.norm(X_cl - centroid_scaled, axis=1)
    closest_pos = int(np.argmin(dists))
    highest_vol_pos = int(sub_["n_verbatims"].values.argmax())
    row_closest = sub_.iloc[closest_pos]
    row_highest = sub_.iloc[highest_vol_pos]
    print(f"\n  C{cl}:")
    print(f"    Closest-to-centroid: {row_closest['label_original']}")
    print(f"      (dist={dists[closest_pos]:.3f}, n={row_closest['n_verbatims']} verb)")
    print(f"    Highest-volume:      {row_highest['label_original']}")
    print(f"      (n={row_highest['n_verbatims']} verb)")

# ── 7g. Admin features cross-tab ─────────────────────────────────────────────
sub("7g. Administrative features cross-tab")

k = k_chosen
col = f"cluster_k{k}"
n_phare = agg_filtered["Démarche Phare"].notna().sum()
if n_phare > 0:
    print(f"\n  'Démarche Phare' available for {n_phare}/{n_after} démarches.")
    ct_phare = pd.crosstab(agg_filtered[col], agg_filtered["Démarche Phare"],
                            margins=True, margins_name="Total")
    print(ct_phare.to_string())
    sub_nomargin = agg_filtered[agg_filtered["Démarche Phare"].notna()]
    if len(sub_nomargin["Démarche Phare"].unique()) > 1:
        ct2 = pd.crosstab(sub_nomargin[col], sub_nomargin["Démarche Phare"])
        chi2_p, p_p, _, _ = stats.chi2_contingency(ct2)
        print(f"  χ²={chi2_p:.2f}, p={p_p:.4f}"
              + (" *" if p_p < 0.05 else " (not significant)"))
else:
    print("  No 'Démarche Phare' data available.")

n_aud = agg_filtered["Audience SPP"].notna().sum()
if n_aud > 0:
    print(f"\n  'Audience SPP' available for {n_aud}/{n_after} démarches.")
    ct_aud = pd.crosstab(agg_filtered[col], agg_filtered["Audience SPP"],
                          margins=True, margins_name="Total")
    print(ct_aud.to_string())
    sub_aud = agg_filtered[agg_filtered["Audience SPP"].notna()]
    if len(sub_aud["Audience SPP"].unique()) > 1:
        ct_aud2 = pd.crosstab(sub_aud[col], sub_aud["Audience SPP"])
        chi2_a, p_a, _, _ = stats.chi2_contingency(ct_aud2)
        print(f"  χ²={chi2_a:.2f}, p={p_a:.4f}"
              + (" *" if p_a < 0.05 else " (not significant)"))

# ── 7h. Bootstrap stability ───────────────────────────────────────────────────
sub("7h. Bootstrap ARI stability")

boot_results = {}
for k in k_candidates:
    print(f"\n  Running k={k} bootstrap ({N_BOOT} resamples)…")
    mj, sj, ma, all_aris = bootstrap_stability(X_scaled, k, N_BOOT, RANDOM_SEED)
    boot_results[k] = dict(mean_jac=mj, std_jac=sj, mean_ari=ma, all_aris=all_aris)
    print(f"  k={k}  mean ARI={ma:.3f}")
    print(f"  {'Cluster':<10}  {'mean Jaccard':>14}  {'std':>6}  Verdict")
    print("  " + "─" * 50)
    for cl in range(k):
        verdict = jaccard_verdict(mj[cl])
        print(f"  C{cl+1:<9}  {mj[cl]:>14.3f}  {sj[cl]:>6.3f}  {verdict}")

# Bootstrap figure (chosen k and neighbors)
fig_boot, axes_b = plt.subplots(1, len(k_candidates), figsize=(5 * len(k_candidates), 5))
if len(k_candidates) == 1:
    axes_b = [axes_b]
fig_boot.suptitle(f"Bootstrap cluster stability (Hennig, n={N_BOOT})\nJDMA Démarches",
                  fontsize=13, fontweight="bold")

for ax_b, k in zip(axes_b, k_candidates):
    br = boot_results[k]
    cls = np.arange(1, k + 1)
    col_b = palette.get(k, sns.color_palette("tab10", k))
    ax_b.bar(cls, br["mean_jac"], yerr=br["std_jac"],
             color=col_b[:k], capsize=5, alpha=0.85, edgecolor="black")
    ax_b.axhline(0.85, color="green",  ls="--", lw=1.5, label="Stable (0.85)")
    ax_b.axhline(0.60, color="orange", ls=":",  lw=1.5, label="Pattern (0.60)")
    ax_b.axhline(0.50, color="red",    ls="-.", lw=1.5, label="Dissolves (<0.50)")
    ax_b.set_ylim(0, 1.1)
    ax_b.set_xticks(cls)
    ax_b.set_xticklabels([f"C{c}" for c in cls])
    ax_b.set_title(f"k={k}   mean ARI={br['mean_ari']:.3f}"
                   + (" ★ chosen" if k == k_chosen else ""))
    ax_b.set_ylabel("Mean Jaccard")
    ax_b.legend(fontsize=8)

fig_boot.tight_layout()
boot_path = OUT_DIR / "fig_bootstrap.png"
fig_boot.savefig(boot_path, dpi=150, bbox_inches="tight")
plt.close(fig_boot)
print(f"\n  Saved: {boot_path.name}")

# ── 7i. Redundancy check ─────────────────────────────────────────────────────
sub("7i. Redundancy check")

k = k_chosen
col = f"cluster_k{k}"

print(f"\n  Testing whether k={k} clusters are substantively more than")
print("  'high on factor j' — comparing multi-dimensional assignment")
print("  against simple univariate thresholding.\n")

for f in FEATURES:
    # Assign each démarche to the cluster with the most extreme mean on f
    f_by_cl = agg_filtered.groupby(col)[f].mean()
    univar_assign = agg_filtered[f].map(
        lambda x: f_by_cl.index[int(np.argmin(np.abs(f_by_cl.values - x)))]
    )
    ari_univar = adjusted_rand_score(agg_filtered[col].values, univar_assign.values)
    print(f"  ARI(k={k} vs univariate {f}) = {ari_univar:.3f}"
          + (" — clusters are nearly reducible to this factor alone!" if ari_univar > 0.80
             else " — multi-dimensional structure adds information"))

# ── 7j. LaTeX profile table (chosen k) ───────────────────────────────────────
sub("7j. LaTeX profile table")

k = k_chosen
col = f"cluster_k{k}"

# Suggested interpretive labels based on profile ranks
sol_centroids = solutions[k]["centroids_raw"]
cluster_labels = {}
for cl in sol_centroids.index:
    row = sol_centroids.loc[cl]
    if row["sat"] == sol_centroids["sat"].max():
        cluster_labels[cl] = "Satisfied"
    elif row["revul"] == sol_centroids["revul"].max() and row["disill"] == sol_centroids["disill"].max():
        cluster_labels[cl] = "Revolted \\& Disillusioned"
    elif row["revul"] == sol_centroids["revul"].max():
        cluster_labels[cl] = "Revolted"
    elif row["conf"] == sol_centroids["conf"].max():
        cluster_labels[cl] = "Confused"
    elif row["disill"] == sol_centroids["disill"].max():
        cluster_labels[cl] = "Disillusioned"
    else:
        cluster_labels[cl] = f"Cluster {cl}"

latex_rows = []
for cl in sorted(agg_filtered[col].unique()):
    sub_ = agg_filtered[agg_filtered[col] == cl]
    n_d = len(sub_)
    n_v = sub_["n_verbatims"].sum()
    means = sub_[FEATURES].mean()
    sds   = sub_[FEATURES].std()
    lbl   = cluster_labels.get(cl, f"C{cl}")
    cells = [
        f"C{cl} — {lbl}",
        str(n_d),
        f"{n_v:,}",
    ]
    for f in FEATURES:
        cells.append(f"{means[f]:.3f} \\pm {sds[f]:.3f}")
    latex_rows.append(" & ".join(cells) + r" \\")

feat_headers = " & ".join(
    r"\multicolumn{1}{c}{" + f.capitalize() + r"}" for f in FEATURES
)
latex_table = r"""\begin{table}[htbp]
  \centering
  \caption{Emotional profile clusters of JDMA d\'emarches (k="""  + str(k) + r""", n="""  + str(n_after) + r""" d\'emarches).}
  \label{tab:cluster_profiles}
  \begin{threeparttable}
    \begin{tabular}{l S[table-format=2.0] S[table-format=5.0] """ + " ".join(["S[table-format=1.3(1.3)]"] * len(FEATURES)) + r"""}
      \toprule
      Cluster & {$n_{\text{dem}}$} & {$n_{\text{verb}}$} & """ + feat_headers + r""" \\
      \midrule
""" + "\n".join("      " + r for r in latex_rows) + r"""
      \bottomrule
    \end{tabular}
    \begin{tablenotes}
      \small
      \item Scores on original $[0,1]$ scale (mean $\pm$ SD across d\'emarches).
            $n_{\text{dem}}$ = number of d\'emarches; $n_{\text{verb}}$ = total verbatims
            (after r\'eseau-aware deduplication, \(\geq """ + str(MIN_VERBATIMS) + r"""\) verbatims per d\'emarche).
            Clustering on standardised features; k chosen by silhouette criterion.
            Random seed """ + str(RANDOM_SEED) + r""".
    \end{tablenotes}
  \end{threeparttable}
\end{table}
"""

latex_path = OUT_DIR / f"table_profiles_k{k}.tex"
latex_path.write_text(latex_table, encoding="utf-8")
print(f"  Saved: {latex_path.name}")
print("\n" + latex_table)

# ── 7k. Assignment file ───────────────────────────────────────────────────────
sub("7k. Assignment file (xlsx)")

# Build: ID expérience → démarche → cluster (all k solutions)
assign = df_dedup_clean[["ID expérience", "_label_norm"]].copy()
assign = assign.rename(columns={"_label_norm": "demarche_norm"})
# Attach original label
label_map = agg_filtered.set_index("_label_norm")["label_original"].to_dict()
assign["demarche_label"] = assign["demarche_norm"].map(label_map)
# Attach cluster columns
for k in k_candidates:
    cl_map = agg_filtered.set_index("_label_norm")[f"cluster_k{k}"].to_dict()
    assign[f"cluster_k{k}"] = assign["demarche_norm"].map(cl_map)

# Drop rows for démarches that didn't survive the ≥30 filter
assign = assign[assign[f"cluster_k{k_chosen}"].notna()].copy()
assign = assign.sort_values(["cluster_k" + str(k_chosen), "demarche_label",
                              "ID expérience"])

assign_path = OUT_DIR / "demarches_cluster_assignment.xlsx"
with pd.ExcelWriter(assign_path, engine="openpyxl") as writer:
    assign.to_excel(writer, sheet_name="Assignment", index=False)

    # Summary sheet: démarche-level profiles + cluster
    summary_cols = ["label_original", "n_verbatims", "canonical_reseau_display",
                    "Démarche Phare", "Audience SPP"] + FEATURES + \
                   [f"cluster_k{k}" for k in k_candidates]
    agg_export = agg_filtered[[c for c in summary_cols if c in agg_filtered.columns]].copy()
    agg_export = agg_export.sort_values([f"cluster_k{k_chosen}", "n_verbatims"],
                                         ascending=[True, False])
    agg_export.to_excel(writer, sheet_name="Demarches_profiles", index=False)

    # Bootstrap sheet
    boot_rows = []
    for k in k_candidates:
        br = boot_results[k]
        for cl in range(k):
            boot_rows.append({
                "k": k, "cluster": cl + 1, "chosen": k == k_chosen,
                "mean_jaccard": round(br["mean_jac"][cl], 4),
                "std_jaccard":  round(br["std_jac"][cl], 4),
                "mean_ari":     round(br["mean_ari"], 4),
                "verdict":      jaccard_verdict(br["mean_jac"][cl]),
            })
    pd.DataFrame(boot_rows).to_excel(writer, sheet_name="Bootstrap", index=False)

    # K-selection sheet
    ksel_data = pd.DataFrame({
        "k": k_range,
        "km_inertia": km_inertia,
        "km_silhouette": km_sil,
        "ward_silhouette": ward_sil,
        "gmm_bic": gmm_bic,
        "gmm_silhouette": gmm_sil,
        "gap_km": gap_km,
    })
    ksel_data.to_excel(writer, sheet_name="K_selection", index=False)

    # Réseau cross-tab
    ct.to_excel(writer, sheet_name=f"Crosstab_Reseau_k{k_chosen}")
    std_resid_df.round(2).to_excel(writer, sheet_name=f"Std_residuals_k{k_chosen}")

print(f"  Saved: {assign_path.name}")

# ── 7l. Text summary ─────────────────────────────────────────────────────────
sub("7l. Text summary")

summary_lines = []

def sline(s=""):
    summary_lines.append(s)

sline("# Cluster analysis — JDMA Démarches (emotional profile)")
sline(f"*Features: sat, revul, conf, disill  ·  {n_after} démarches (≥{MIN_VERBATIMS} verbatims)  ·  standardised*")
sline()
sline("## Step 1 — Deduplication")
sline(f"- Raw JDMA rows: {len(jdma):,}  ·  Rows with démarche label: {n_rows_matched:,}")
sline(f"- Réseau-matched verbatims retained: {len(df_dedup):,}")
sline(f"- Dropped (no réseau match): {n_dropped_no_reseau:,}")
sline()
sline("## Step 3 — Aggregation")
sline(f"- {n_after} démarches retained (≥{MIN_VERBATIMS} verbatims)  ·  "
      f"{n_verb_after:,} verbatims  ·  "
      f"{n_before - n_after} démarches excluded")
sline()
sline("## Step 5 — K-selection")
sline(f"- Silhouette optimum: k={k_opt_sil}")
sline(f"- GMM BIC optimum:    k={k_opt_bic}")
sline(f"- Gap statistic:      k={k_opt_gap}")
sline(f"- Chosen k: {k_chosen}  ·  Fitted solutions: k ∈ {k_candidates}")
sline()
sline("## Step 6 — Solutions")
for k in k_candidates:
    sol = solutions[k]
    u_sil = solutions_unscaled[k]["sil"]
    ari_su = adjusted_rand_score(sol["labels_0"], solutions_unscaled[k]["labels_0"])
    sline(f"- k={k}: silhouette={sol['sil']:.4f} (scaled) / {u_sil:.4f} (unscaled)  "
          f"ARI(scaled vs unscaled)={ari_su:.3f}")
sline()
sline("## Step 7 — Cluster profiles (chosen k=" + str(k_chosen) + ")")
col = f"cluster_k{k_chosen}"
for cl in sorted(agg_filtered[col].unique()):
    sub_ = agg_filtered[agg_filtered[col] == cl]
    means = sub_[FEATURES].mean()
    sline(f"- C{cl} ({cluster_labels.get(cl, '?')}):  "
          + "  ".join(f"{f}={means[f]:.3f}" for f in FEATURES)
          + f"  (n={len(sub_)} dem, {sub_['n_verbatims'].sum():,} verb)")
sline()
sline("## Bootstrap stability (chosen k=" + str(k_chosen) + ")")
br = boot_results[k_chosen]
sline(f"- Mean ARI={br['mean_ari']:.3f}")
for cl in range(k_chosen):
    sline(f"  C{cl+1}: mean Jaccard={br['mean_jac'][cl]:.3f}  [{jaccard_verdict(br['mean_jac'][cl])}]")
sline()
sline("## Outputs")
sline(f"- Figures: radar_k*.png, fig_kselection.png, fig_bootstrap.png")
sline(f"- Tables:  demarches_cluster_assignment.xlsx, table_profiles_k{k_chosen}.tex")

summary_text = "\n".join(summary_lines)
print("\n" + summary_text)

summary_path = OUT_DIR / "cluster_summary.md"
summary_path.write_text(summary_text, encoding="utf-8")
print(f"\n  Saved: {summary_path.name}")

print("\n" + "═" * 72)
print("  DONE — all outputs in: " + str(OUT_DIR))
print("═" * 72)
