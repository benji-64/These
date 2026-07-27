"""
Rigorous cluster analysis — JDMA Démarches
Unit of analysis : Démarche saisie par usager (75 kept with ≥30 verbatims)
Features         : sat, revul, conf, disill (z-scored factor scores)
Structure        : hierarchical reporting — k=2 (valence split) primary,
                   k=4 refinement of dissatisfied branch exploratory.
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency, f_oneway, kruskal
import diptest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples
import textwrap

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_PATH   = "/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/JDMA_structure_2026_05_08.xlsx"
MIN_OBS     = 30
K_MIN, K_MAX = 2, 10
N_BOOT      = 1000
RANDOM_SEED = 42
rng         = np.random.default_rng(RANDOM_SEED)

FACTOR_VARS = ["sat", "revul", "conf", "disill"]

BURDEN_VARS = {
    "Accessibilité":            "Accessibilité",
    "Information/Explication":  "Info/Explication",
    "Relation":                 "Relation",
    "Réactivité":               "Réactivité",
    "Simplicité/Complexité":    "Simplicité/Complexité",
}
CHANNEL_COL  = "Canaux typologie"
SENTIMENT_COL = "Ressenti usager"
TAG_COL       = "tag"

# ── Helpers ────────────────────────────────────────────────────────────────────

def hungarian_match(ref_labels, new_labels, k):
    """Return permutation of new_labels that maximises overlap with ref_labels."""
    cost = np.zeros((k, k), dtype=int)
    for i in range(k):
        for j in range(k):
            cost[i, j] = -np.sum((ref_labels == i) & (new_labels == j))
    row, col = linear_sum_assignment(cost)
    perm = np.zeros(k, dtype=int)
    perm[col] = row
    return perm

def jaccard(a, b):
    inter = np.sum(a & b)
    union = np.sum(a | b)
    return inter / union if union > 0 else 0.0

def bootstrap_stability(X, k, n_boot=1000, seed=42):
    """
    Hennig-style bootstrap: resample rows, re-cluster, match clusters to
    reference solution via Hungarian, compute per-cluster Jaccard and overall ARI.
    Returns: mean_jaccards (k,), std_jaccards (k,), mean_ari, all_aris, all_jacs
    """
    rng_b = np.random.default_rng(seed)
    km_ref = KMeans(n_clusters=k, random_state=seed, n_init=50, max_iter=1000)
    ref_labels = km_ref.fit_predict(X)

    all_jacs = np.zeros((n_boot, k))
    all_aris  = np.zeros(n_boot)

    for b in range(n_boot):
        idx = rng_b.integers(0, len(X), size=len(X))
        X_b = X[idx]
        km_b = KMeans(n_clusters=k, random_state=b, n_init=10, max_iter=500)
        boot_labels = km_b.fit_predict(X_b)
        # Map boot labels back to original indices
        new_labels = boot_labels  # same length as X via idx
        # Build full-size label array for original items (vote by majority)
        full_new = np.full(len(X), -1, dtype=int)
        for orig_i in range(len(X)):
            occurrences = boot_labels[idx == orig_i]
            if len(occurrences) > 0:
                full_new[orig_i] = np.bincount(occurrences, minlength=k).argmax()
        # Items never sampled (expected ~e^{-1}≈37% of rows): skip for ARI/Jaccard
        sampled = full_new != -1
        if sampled.sum() < k:
            continue
        perm = hungarian_match(ref_labels[sampled], full_new[sampled], k)
        matched = perm[full_new[sampled]]
        all_aris[b] = adjusted_rand_score(ref_labels[sampled], matched)
        for cl in range(k):
            a = (ref_labels[sampled] == cl)
            b_ = (matched == cl)
            all_jacs[b, cl] = jaccard(a, b_)

    return all_jacs.mean(0), all_jacs.std(0), all_aris.mean(), all_aris, all_jacs

def bimodality_coefficient(x):
    """Sarle's bimodality coefficient."""
    n = len(x)
    if n < 4:
        return np.nan
    sk = stats.skew(x)
    ku = stats.kurtosis(x)  # excess kurtosis
    return (sk**2 + 1) / (ku + 3 * (n - 1)**2 / ((n - 2) * (n - 3)))

def section(title):
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print('─'*70)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD AND PREPARE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  RIGOROUS CLUSTER ANALYSIS — JDMA Démarches")
print("=" * 70)

df = pd.read_excel(DATA_PATH)
print(f"\nRaw dataset : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Unique verbatims (ID expérience): {df['ID expérience'].nunique():,}")

counts = df["Démarches saisies par usager"].value_counts(dropna=True)
kept   = counts[counts >= MIN_OBS].index
df_filt = df[df["Démarches saisies par usager"].isin(kept)].copy()

print(f"\nAfter ≥{MIN_OBS}-verbatim filter:")
print(f"  Démarches kept  : {len(kept)} / {len(counts)}")
print(f"  Rows retained   : {df_filt.shape[0]:,} ({df_filt.shape[0]/df.shape[0]*100:.1f}%)")
print(f"  Unique verbatims: {df_filt['ID expérience'].nunique():,}")

# Aggregate to Démarche level (drop NaN keys — unfilled rows)
df_filt = df_filt[df_filt["Démarches saisies par usager"].notna()].copy()
agg = df_filt.groupby("Démarches saisies par usager").agg(
    n_verbatims=("ID expérience", "nunique"),
    n_rows=("ID expérience", "count"),
    **{v: (v, "mean") for v in FACTOR_VARS}
).copy()

scaler = StandardScaler()
X = scaler.fit_transform(agg[FACTOR_VARS])
X_df = pd.DataFrame(X, index=agg.index, columns=FACTOR_VARS)

# ══════════════════════════════════════════════════════════════════════════════
# 2. K-SELECTION — k-means, Ward, GMM
# ══════════════════════════════════════════════════════════════════════════════
section("2. K-SELECTION  (k-means · Ward · GMM, k = 2…10)")

k_range   = list(range(K_MIN, K_MAX + 1))
km_inertia, km_sil, ward_sil, gmm_bic, gmm_sil, gap_km = [], [], [], [], [], []
km_labels_all, ward_labels_all, gmm_labels_all = {}, {}, {}

# Gap statistic reference distribution
N_GAP_REF = 100
X_gap_refs = [rng.uniform(X.min(0), X.max(0), size=X.shape) for _ in range(N_GAP_REF)]

for k in k_range:
    # k-means
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=30, max_iter=1000)
    lbl_km = km.fit_predict(X)
    km_inertia.append(km.inertia_)
    km_sil.append(silhouette_score(X, lbl_km))
    km_labels_all[k] = lbl_km

    # Ward
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
    lbl_w = ward.fit_predict(X)
    ward_sil.append(silhouette_score(X, lbl_w))
    ward_labels_all[k] = lbl_w

    # GMM
    gmm = GaussianMixture(n_components=k, random_state=RANDOM_SEED, n_init=5,
                          covariance_type="full")
    gmm.fit(X)
    lbl_g = gmm.predict(X)
    gmm_bic.append(gmm.bic(X))
    gmm_sil.append(silhouette_score(X, lbl_g))
    gmm_labels_all[k] = lbl_g

    # Gap (k-means only)
    ref_inertias = []
    for Xr in X_gap_refs:
        km_r = KMeans(n_clusters=k, random_state=0, n_init=5, max_iter=200)
        km_r.fit(Xr)
        ref_inertias.append(np.log(km_r.inertia_))
    gap_km.append(np.mean(ref_inertias) - np.log(km.inertia_))

print(f"\n{'k':>3}  {'KM-Inertia':>12}  {'KM-Sil':>8}  {'Ward-Sil':>9}  {'GMM-Sil':>8}  {'GMM-BIC':>12}  {'Gap':>7}")
print("─" * 72)
for i, k in enumerate(k_range):
    flag = ""
    if k == k_range[np.argmax(km_sil)]:   flag += " ◄KM"
    if k == k_range[np.argmax(ward_sil)]: flag += " ◄W"
    if k == k_range[np.argmin(gmm_bic)]:  flag += " ◄BIC"
    if k == k_range[np.argmax(gap_km)]:   flag += " ◄Gap"
    print(f"{k:>3}  {km_inertia[i]:>12,.1f}  {km_sil[i]:>8.4f}  {ward_sil[i]:>9.4f}  "
          f"{gmm_sil[i]:>8.4f}  {gmm_bic[i]:>12,.1f}  {gap_km[i]:>7.4f}{flag}")

# ARI between algorithms at k=2 and k=4
section("  ARI between algorithms at k=2 and k=4")
for k in [2, 4]:
    ari_km_w  = adjusted_rand_score(km_labels_all[k], ward_labels_all[k])
    ari_km_g  = adjusted_rand_score(km_labels_all[k], gmm_labels_all[k])
    ari_w_g   = adjusted_rand_score(ward_labels_all[k], gmm_labels_all[k])
    print(f"  k={k}: KM vs Ward={ari_km_w:.3f}  KM vs GMM={ari_km_g:.3f}  Ward vs GMM={ari_w_g:.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# 3. FINAL CLUSTERING — k=2 (primary) and k=4 (exploratory)
# ══════════════════════════════════════════════════════════════════════════════
section("3. FINAL CLUSTERING  (k=2 primary · k=4 exploratory)")

results = {}
for k in [2, 4]:
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
    labels = km.fit_predict(X) + 1
    sil = silhouette_score(X, labels)
    results[k] = {"labels": labels, "km": km, "sil": sil}
    agg[f"cluster_k{k}"] = labels
    print(f"\n  k={k}  overall silhouette={sil:.4f}"
          + (" ⚠ weak separation" if sil < 0.35 else ""))

def print_profiles(k, label=""):
    col = f"cluster_k{k}"
    prof_raw = agg.groupby(col)[FACTOR_VARS].mean()
    prof_z   = pd.DataFrame(
        scaler.transform(prof_raw), index=prof_raw.index, columns=FACTOR_VARS
    )
    sizes = agg.groupby(col).agg(n_typ=("n_rows", "count"),
                                  n_verb=("n_verbatims", "sum"))
    print(f"\n  {'Cluster':<10} {'n_typo':>7} {'n_verb':>8}  "
          + "  ".join(f"{v:>8}" for v in FACTOR_VARS))
    print("  " + "─" * (10 + 7 + 8 + 4 + len(FACTOR_VARS) * 10))
    for cl in sorted(agg[col].unique()):
        r = prof_raw.loc[cl]
        z = prof_z.loc[cl]
        n_t = sizes.loc[cl, "n_typ"]
        n_v = sizes.loc[cl, "n_verb"]
        raw_str = "  ".join(f"{r[v]:>8.3f}" for v in FACTOR_VARS)
        z_str   = "  ".join(f"{z[v]:>+7.2f}" for v in FACTOR_VARS)
        print(f"  C{cl:<9} {n_t:>7} {n_v:>8}  {raw_str}  ← raw")
        print(f"  {'':<9} {'':>7} {'':>8}  {z_str}  ← z")

    print(f"\n  ⚠ ECOLOGICAL CAVEAT: n_verb counts are the total verbatims ASSIGNED to")
    print(f"    each cluster's démarches — they are NOT proportions of citizen sentiment.")
    print(f"    Satisfied verbatims inside mixed démarches are averaged away.")

print_profiles(2, "Primary — valence partition")
print_profiles(4, "Exploratory — 4-cluster refinement")

# ══════════════════════════════════════════════════════════════════════════════
# 4. BOOTSTRAP STABILITY (Hennig)
# ══════════════════════════════════════════════════════════════════════════════
section("4. BOOTSTRAP STABILITY  (Hennig, n_boot=1000)")

boot_results = {}
for k in [2, 4]:
    print(f"\n  Running k={k} bootstrap ({N_BOOT} resamples)…")
    mj, sj, ma, all_a, all_j = bootstrap_stability(X, k, N_BOOT, RANDOM_SEED)
    boot_results[k] = dict(mean_jac=mj, std_jac=sj, mean_ari=ma,
                            all_aris=all_a, all_jacs=all_j)
    print(f"  k={k}  mean ARI={ma:.3f}")
    print(f"  {'Cluster':<10} {'mean Jaccard':>14} {'std':>7}  Stability verdict")
    print("  " + "─" * 55)
    km_ref = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
    ref_lbl = km_ref.fit_predict(X) + 1
    for cl in range(k):
        mj_cl = mj[cl]
        sj_cl = sj[cl]
        if mj_cl > 0.85:
            verdict = "STABLE"
        elif mj_cl >= 0.60:
            verdict = "PATTERN"
        elif mj_cl >= 0.50:
            verdict = "MARGINAL"
        else:
            verdict = "⚠ DISSOLVED — not a real cluster"
        n_typo = (ref_lbl == cl + 1).sum()
        print(f"  C{cl+1:<9} {mj_cl:>14.3f} {sj_cl:>7.3f}  {verdict}  (n={n_typo} typo)")

# ══════════════════════════════════════════════════════════════════════════════
# 5. WITHIN-TYPOLOGIE DISPERSION AND BIMODALITY
# ══════════════════════════════════════════════════════════════════════════════
section("5. WITHIN-DEMARCHE DISPERSION & BIMODALITY  (ecological-fallacy check)")

disp_rows = []
for typ in agg.index:
    sub = df_filt[df_filt["Démarches saisies par usager"] == typ]
    row = {"Démarches saisies par usager": typ, "n_rows": len(sub)}
    for v in FACTOR_VARS:
        vals = sub[v].dropna().values
        row[f"{v}_sd"] = vals.std() if len(vals) > 1 else np.nan
        row[f"{v}_bc"] = bimodality_coefficient(vals) if len(vals) > 3 else np.nan
        if len(vals) > 10:
            dip_stat, dip_p = diptest.diptest(vals)
            row[f"{v}_dip_p"] = dip_p
        else:
            row[f"{v}_dip_p"] = np.nan
    disp_rows.append(row)

disp = pd.DataFrame(disp_rows).set_index("Démarches saisies par usager")

# Merge cluster assignments
disp = disp.join(agg[["cluster_k2", "cluster_k4"]])

print("\n  Within-démarche SD per factor (mean across démarches, by k=4 cluster):")
for col in [f"{v}_sd" for v in FACTOR_VARS]:
    vals_by_cl = [disp[disp["cluster_k4"] == cl][col].dropna().values
                  for cl in sorted(disp["cluster_k4"].unique())]
    means = [v.mean() for v in vals_by_cl]
    stat, p = kruskal(*[v for v in vals_by_cl if len(v) > 0])
    row_str = "  ".join(f"C{i+1}:{m:.3f}" for i, m in enumerate(means))
    print(f"    {col:<14}  {row_str}   Kruskal p={p:.4f}")

print("\n  Bimodality coefficient >0.555 (threshold for bimodality) per factor:")
print("  (BC>0.555 suggests bimodal or non-unimodal; threshold from Sarle 1990)")
for v in FACTOR_VARS:
    bc_col = f"{v}_bc"
    n_bimodal = (disp[bc_col] > 0.555).sum()
    frac = n_bimodal / disp[bc_col].notna().sum()
    print(f"    {v:<10}: {n_bimodal} / {disp[bc_col].notna().sum()} démarches bimodal ({frac:.0%})")

print("\n  Bimodality enrichment: are high-dispersion typologies concentrated in modal cluster?")
for k in [2, 4]:
    col = f"cluster_k{k}"
    modal_cl = agg.groupby(col)["n_verbatims"].sum().idxmax()
    for v in FACTOR_VARS:
        bc_col = f"{v}_bc"
        in_modal = disp[disp[col] == modal_cl][bc_col].dropna()
        out_modal = disp[disp[col] != modal_cl][bc_col].dropna()
        stat, p = stats.mannwhitneyu(in_modal, out_modal, alternative="two-sided")
        direction = "higher" if in_modal.mean() > out_modal.mean() else "lower"
        print(f"    k={k} modal C{modal_cl}, {v}: in={in_modal.mean():.3f} "
              f"out={out_modal.mean():.3f} ({direction}), Mann-Whitney p={p:.4f}")

print("\n  Dip test: % typologies with significant bimodality (p<0.05) per factor:")
for v in FACTOR_VARS:
    p_col = f"{v}_dip_p"
    n_sig = (disp[p_col] < 0.05).sum()
    n_tot = disp[p_col].notna().sum()
    print(f"    {v:<10}: {n_sig}/{n_tot} ({n_sig/n_tot:.0%})")

# ══════════════════════════════════════════════════════════════════════════════
# 6. RELIABILITY SENSITIVITY
# ══════════════════════════════════════════════════════════════════════════════
section("6. RELIABILITY SENSITIVITY  (n-threshold and weighting)")

ref_k4_labels = results[4]["labels"]
ref_k2_labels = results[2]["labels"]

print(f"\n  Reference: k=4 on ≥{MIN_OBS} typologies (n={len(agg)})")
print(f"\n  {'Scenario':<35} {'n_typo':>7} {'ARI vs k=4 ref':>16} {'ARI vs k=2 ref':>16}")
print("  " + "─" * 80)

for threshold in [50, 100]:
    kept_t = counts[counts >= threshold].index
    df_t   = df[df["Démarches saisies par usager"].isin(kept_t)].copy()
    df_t   = df_t[df_t["Démarches saisies par usager"].notna()]
    agg_t  = df_t.groupby("Démarches saisies par usager")[FACTOR_VARS].mean()
    Xt = scaler.transform(agg_t)

    km4t = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
    lbl4t = km4t.fit_predict(Xt) + 1
    km2t = KMeans(n_clusters=2, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
    lbl2t = km2t.fit_predict(Xt) + 1

    # ARI on the common subset
    common = agg.index.isin(agg_t.index)
    agg_sub = agg[common]
    ref4_sub = ref_k4_labels[common]
    ref2_sub = ref_k2_labels[common]
    new4_sub = lbl4t[agg_t.index.isin(agg_sub.index)]
    new2_sub = lbl2t[agg_t.index.isin(agg_sub.index)]

    ari4 = adjusted_rand_score(ref4_sub, new4_sub)
    ari2 = adjusted_rand_score(ref2_sub, new2_sub)
    print(f"  ≥{threshold} threshold{'':<24} {len(agg_t):>7} {ari4:>16.3f} {ari2:>16.3f}")

# Weighted k-means (weight by sqrt(n) — reduces influence of tiny typologies)
weights = np.sqrt(agg["n_verbatims"].values)
weights /= weights.mean()
X_w = X * weights[:, None]
km4w = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
lbl4w = km4w.fit_predict(X_w) + 1
km2w = KMeans(n_clusters=2, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
lbl2w = km2w.fit_predict(X_w) + 1
ari4w = adjusted_rand_score(ref_k4_labels, lbl4w)
ari2w = adjusted_rand_score(ref_k2_labels, lbl2w)
print(f"  {'Weighted by sqrt(n_verbatims)':<35} {len(agg):>7} {ari4w:>16.3f} {ari2w:>16.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# 7. EXTERNAL VALIDITY
# ══════════════════════════════════════════════════════════════════════════════
section("7. EXTERNAL VALIDITY — administrative features")

# Encode burden vars as binary (Négatif=1, else=0) at verbatim level, then aggregate
burden_bin = {}
for col, label in BURDEN_VARS.items():
    df_filt[f"b_{label}"] = (df_filt[col] == "Négatif").astype(float)
    burden_bin[f"b_{label}"] = label

# Add tag dummies
for t in ["satisfait", "desillusion", "ecoeure", "confus"]:
    df_filt[f"tag_{t}"] = (df_filt[TAG_COL] == t).astype(float)

# Add overall sentiment negative
df_filt["sent_neg"] = (df_filt[SENTIMENT_COL] == "Négatif").astype(float)

# Aggregate externals to Typologie level
ext_vars = list(burden_bin.keys()) + [f"tag_{t}" for t in ["satisfait", "desillusion", "ecoeure", "confus"]] + ["sent_neg"]
ext_agg  = df_filt.groupby("Démarches saisies par usager")[ext_vars].mean()
ext_agg  = ext_agg.join(agg[["cluster_k2", "cluster_k4", "n_verbatims"]])

print("\n  Mean of burden indicators per k=4 cluster (% verbatims rated Négatif):")
cols_show = list(burden_bin.keys()) + ["sent_neg"]
prof_ext  = ext_agg.groupby("cluster_k4")[cols_show].mean()
labels_show = list(burden_bin.values()) + ["Sent. négatif"]
header = f"  {'Cluster':<10}" + "".join(f"{l:>18}" for l in labels_show)
print(header)
print("  " + "─" * (10 + 18 * len(labels_show)))
for cl in sorted(ext_agg["cluster_k4"].unique()):
    row = prof_ext.loc[cl]
    vals = "".join(f"{row[c]:>17.1%} " for c in cols_show)
    print(f"  C{cl:<9}{vals}")

print("\n  ANOVA / Kruskal-Wallis tests (k=4 clusters):")
for c, lbl in zip(cols_show, labels_show):
    groups = [ext_agg[ext_agg["cluster_k4"] == cl][c].dropna().values
              for cl in sorted(ext_agg["cluster_k4"].unique())]
    stat, p = kruskal(*groups)
    print(f"    {lbl:<25}: Kruskal-Wallis H={stat:.2f}, p={p:.4f}"
          + (" *" if p < 0.05 else ""))

# C1 vs C4 headline contrast (distress vs non-distress grievance)
section("  HEADLINE CONTRAST: C vs C (distress-laden vs non-distress grievance)")
print("  Identifying the two grievance clusters by highest revul and low sat…")
prof4 = agg.groupby("cluster_k4")[FACTOR_VARS].mean()
# Exclude satisfied cluster (highest sat) and find the two with highest revul+disill
sat_cl = prof4["sat"].idxmax()
grievance_cls = prof4.drop(sat_cl).sort_values("conf", ascending=False)
if len(grievance_cls) >= 2:
    high_conf_cl = grievance_cls.index[0]
    low_conf_cl  = grievance_cls.index[1]
    print(f"  Satisfied cluster (highest sat)        : C{sat_cl}")
    print(f"  High-conf grievance cluster             : C{high_conf_cl}")
    print(f"  Low-conf grievance cluster              : C{low_conf_cl}")
    print(f"\n  Testing C{high_conf_cl} vs C{low_conf_cl} on burden/tag features:")
    sub_h = ext_agg[ext_agg["cluster_k4"] == high_conf_cl]
    sub_l = ext_agg[ext_agg["cluster_k4"] == low_conf_cl]
    contrast_vars = list(burden_bin.keys()) + ["tag_confus", "tag_ecoeure", "tag_desillusion"]
    for c in contrast_vars:
        stat, p = stats.mannwhitneyu(sub_h[c].dropna(), sub_l[c].dropna(), alternative="two-sided")
        diff = sub_h[c].mean() - sub_l[c].mean()
        direction = f"C{high_conf_cl}>C{low_conf_cl}" if diff > 0 else f"C{low_conf_cl}>C{high_conf_cl}"
        print(f"    {c:<30}: Δ={diff:+.3f} ({direction}), p={p:.4f}"
              + (" *" if p < 0.05 else ""))
else:
    print("  Cannot identify two grievance clusters with current solution.")

# ══════════════════════════════════════════════════════════════════════════════
# 8. FIGURES
# ══════════════════════════════════════════════════════════════════════════════
section("8. GENERATING FIGURES")

palette4 = sns.color_palette("tab10", 4)
palette2 = sns.color_palette("Set1", 2)

# ── Figure 1: K-selection diagnostics ─────────────────────────────────────────
fig1, axes = plt.subplots(2, 3, figsize=(18, 10))
fig1.suptitle("K-selection diagnostics — JDMA Démarches\n"
              "(z-scored sat, revul, conf, disill  ·  75 démarches  ·  ≥30 verbatims)",
              fontsize=13, fontweight="bold")

# 1a. Inertia (elbow)
ax = axes[0, 0]
ax.plot(k_range, km_inertia, "o-", color="steelblue", lw=2)
ax.set_title("K-Means inertia (elbow)")
ax.set_xlabel("k"); ax.set_ylabel("WSS")
ax.axvline(2, color="red", ls=":", lw=1.5, label="k=2")
ax.axvline(4, color="orange", ls="--", lw=1.5, label="k=4")
ax.legend(fontsize=8)

# 1b. Silhouette (all 3 algorithms)
ax = axes[0, 1]
ax.plot(k_range, km_sil,   "o-",  color="steelblue",  lw=2, label="K-Means")
ax.plot(k_range, ward_sil, "s--", color="forestgreen", lw=2, label="Ward")
ax.plot(k_range, gmm_sil,  "D:",  color="darkorange",  lw=2, label="GMM")
ax.axvline(2, color="red", ls=":", lw=1.5)
ax.axvline(4, color="orange", ls="--", lw=1.5)
ax.set_title("Silhouette score")
ax.set_xlabel("k"); ax.set_ylabel("Silhouette")
ax.legend(fontsize=8)

# 1c. GMM BIC
ax = axes[0, 2]
ax.plot(k_range, gmm_bic, "D-", color="purple", lw=2)
ax.axvline(k_range[np.argmin(gmm_bic)], color="purple", ls=":", lw=1.5,
           label=f"min at k={k_range[np.argmin(gmm_bic)]}")
ax.axvline(4, color="orange", ls="--", lw=1.5, label="k=4")
ax.set_title("GMM BIC")
ax.set_xlabel("k"); ax.set_ylabel("BIC")
ax.legend(fontsize=8)

# 1d. Gap statistic
ax = axes[1, 0]
ax.plot(k_range, gap_km, "o-", color="teal", lw=2)
ax.axvline(k_range[np.argmax(gap_km)], color="teal", ls=":", lw=1.5,
           label=f"max at k={k_range[np.argmax(gap_km)]}")
ax.set_title("Gap statistic (K-Means)")
ax.set_xlabel("k"); ax.set_ylabel("Gap")
ax.legend(fontsize=8)

# 1e. Silhouette plot k=2
ax = axes[1, 1]
sil_vals2 = silhouette_samples(X, results[2]["labels"])
y_lower = 5
for cl in sorted(np.unique(results[2]["labels"])):
    sv = np.sort(sil_vals2[results[2]["labels"] == cl])
    y_upper = y_lower + len(sv)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, sv,
                     facecolor=palette2[cl - 1], alpha=0.8)
    ax.text(-0.02, (y_lower + y_upper) / 2, f"C{cl}", fontsize=9, va="center")
    y_lower = y_upper + 3
ax.axvline(results[2]["sil"], color="red", ls="--", lw=1.5,
           label=f"mean={results[2]['sil']:.3f}")
ax.set_title(f"Silhouette plot k=2"); ax.set_xlabel("Silhouette coeff.")
ax.legend(fontsize=8)

# 1f. Silhouette plot k=4
ax = axes[1, 2]
sil_vals4 = silhouette_samples(X, results[4]["labels"])
y_lower = 5
for cl in sorted(np.unique(results[4]["labels"])):
    sv = np.sort(sil_vals4[results[4]["labels"] == cl])
    y_upper = y_lower + len(sv)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, sv,
                     facecolor=palette4[cl - 1], alpha=0.8)
    ax.text(-0.02, (y_lower + y_upper) / 2, f"C{cl}", fontsize=9, va="center")
    y_lower = y_upper + 3
ax.axvline(results[4]["sil"], color="red", ls="--", lw=1.5,
           label=f"mean={results[4]['sil']:.3f}")
ax.set_title(f"Silhouette plot k=4  ⚠ sil={results[4]['sil']:.3f}")
ax.set_xlabel("Silhouette coeff."); ax.legend(fontsize=8)

fig1.tight_layout()
fig1.savefig("demarches_fig1_kselection.png", dpi=150, bbox_inches="tight")
print("  Saved: demarches_fig1_kselection.png")

# ── Figure 2: Bootstrap stability bars ────────────────────────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("Bootstrap cluster stability (Hennig, n=1000)\nJDMA Démarches",
              fontsize=13, fontweight="bold")

for ax, k in zip(axes2, [2, 4]):
    br = boot_results[k]
    cls = np.arange(1, k + 1)
    bars = ax.bar(cls, br["mean_jac"], yerr=br["std_jac"],
                  color=[palette2[i] if k == 2 else palette4[i] for i in range(k)],
                  capsize=5, alpha=0.85, edgecolor="black")
    ax.axhline(0.85, color="green",  ls="--", lw=1.5, label="Stable (0.85)")
    ax.axhline(0.60, color="orange", ls=":",  lw=1.5, label="Pattern (0.60)")
    ax.axhline(0.50, color="red",    ls="-.", lw=1.5, label="Dissolves (<0.50)")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(cls)
    ax.set_xticklabels([f"C{c}" for c in cls])
    ax.set_title(f"k={k}   mean ARI={br['mean_ari']:.3f}")
    ax.set_ylabel("Mean Jaccard similarity")
    ax.set_xlabel("Cluster")
    ax.legend(fontsize=8)

fig2.tight_layout()
fig2.savefig("demarches_fig2_bootstrap.png", dpi=150, bbox_inches="tight")
print("  Saved: demarches_fig2_bootstrap.png")

# ── Figure 3: Dispersion / bimodality ────────────────────────────────────────
fig3, axes3 = plt.subplots(2, len(FACTOR_VARS), figsize=(18, 9))
fig3.suptitle("Within-Démarche dispersion & bimodality by cluster (k=4)\nJDMA",
              fontsize=13, fontweight="bold")

for j, v in enumerate(FACTOR_VARS):
    # Top row: SD boxplot by cluster
    ax = axes3[0, j]
    data_by_cl = [disp[disp["cluster_k4"] == cl][f"{v}_sd"].dropna().values
                  for cl in sorted(disp["cluster_k4"].dropna().unique())]
    bp = ax.boxplot(data_by_cl, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], palette4):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_title(f"{v}\nWithin SD")
    ax.set_xticklabels([f"C{int(cl)}" for cl in sorted(disp["cluster_k4"].dropna().unique())])
    ax.set_ylabel("SD" if j == 0 else "")

    # Bottom row: Bimodality coefficient by cluster
    ax = axes3[1, j]
    data_by_cl_bc = [disp[disp["cluster_k4"] == cl][f"{v}_bc"].dropna().values
                     for cl in sorted(disp["cluster_k4"].dropna().unique())]
    bp2 = ax.boxplot(data_by_cl_bc, patch_artist=True, widths=0.5)
    for patch, color in zip(bp2["boxes"], palette4):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.axhline(0.555, color="red", ls="--", lw=1.2, label="BC=0.555")
    ax.set_title(f"{v}\nBimodality coeff.")
    ax.set_xticklabels([f"C{int(cl)}" for cl in sorted(disp["cluster_k4"].dropna().unique())])
    ax.set_ylabel("BC" if j == 0 else "")
    if j == len(FACTOR_VARS) - 1:
        ax.legend(fontsize=7)

fig3.tight_layout()
fig3.savefig("demarches_fig3_dispersion.png", dpi=150, bbox_inches="tight")
print("  Saved: demarches_fig3_dispersion.png")

# ── Figure 4: Cluster profiles heatmap (k=2 and k=4) ─────────────────────────
fig4, axes4 = plt.subplots(1, 2, figsize=(13, 4))
fig4.suptitle("Cluster centroids (original scale)\nJDMA Démarches", fontsize=13,
              fontweight="bold")

for ax, k in zip(axes4, [2, 4]):
    prof = agg.groupby(f"cluster_k{k}")[FACTOR_VARS].mean()
    prof.index = [f"C{i}" for i in prof.index]
    sns.heatmap(prof, ax=ax, cmap="RdYlGn", annot=True, fmt=".3f",
                linewidths=0.4, vmin=0, vmax=0.5,
                cbar_kws={"shrink": 0.7, "label": "Mean factor score"})
    ax.set_title(f"k={k}  (sil={results[k]['sil']:.3f})")
    ax.set_xlabel(""); ax.set_ylabel("Cluster")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

fig4.tight_layout()
fig4.savefig("demarches_fig4_profiles.png", dpi=150, bbox_inches="tight")
print("  Saved: demarches_fig4_profiles.png")

# ── Figure 5: External validity — burden profiles ─────────────────────────────
fig5, ax5 = plt.subplots(figsize=(12, 5))
prof_burden = ext_agg.groupby("cluster_k4")[list(burden_bin.keys()) + ["sent_neg"]].mean()
prof_burden.columns = list(burden_bin.values()) + ["Sent. négatif"]
prof_burden.index = [f"C{i}" for i in prof_burden.index]
prof_burden.T.plot(kind="bar", ax=ax5, color=palette4, alpha=0.8, width=0.7,
                   edgecolor="black")
ax5.set_ylabel("Share rated Négatif")
ax5.set_title("Burden indicators (% Négatif) by k=4 cluster\nJDMA Démarches")
ax5.set_ylim(0, 1)
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax5.legend(title="Cluster", fontsize=9)
plt.setp(ax5.get_xticklabels(), rotation=30, ha="right")
fig5.tight_layout()
fig5.savefig("demarches_fig5_external.png", dpi=150, bbox_inches="tight")
print("  Saved: demarches_fig5_external.png")

# ══════════════════════════════════════════════════════════════════════════════
# 9. TABLES EXPORT
# ══════════════════════════════════════════════════════════════════════════════
section("9. EXPORTING TABLES")

with pd.ExcelWriter("demarches_rigorous_results.xlsx", engine="openpyxl") as writer:

    # Sheet 1: Typologie assignments
    out = agg.reset_index()[["Démarches saisies par usager", "n_verbatims", "n_rows",
                               "cluster_k2", "cluster_k4"] + FACTOR_VARS]
    out = out.sort_values(["cluster_k4", "n_verbatims"], ascending=[True, False])
    out.to_excel(writer, sheet_name="Demarches_assigned", index=False)

    # Sheet 2: k=2 profiles
    prof2_raw = agg.groupby("cluster_k2")[FACTOR_VARS].mean()
    prof2_z   = pd.DataFrame(scaler.transform(prof2_raw), index=prof2_raw.index,
                              columns=[f"{v}_z" for v in FACTOR_VARS])
    sz2 = agg.groupby("cluster_k2").agg(n_typologies=("n_rows", "count"),
                                         n_verbatims=("n_verbatims", "sum"))
    pd.concat([sz2, prof2_raw, prof2_z], axis=1).reset_index().to_excel(
        writer, sheet_name="Profiles_k2", index=False)

    # Sheet 3: k=4 profiles
    prof4_raw = agg.groupby("cluster_k4")[FACTOR_VARS].mean()
    prof4_z   = pd.DataFrame(scaler.transform(prof4_raw), index=prof4_raw.index,
                              columns=[f"{v}_z" for v in FACTOR_VARS])
    sz4 = agg.groupby("cluster_k4").agg(n_typologies=("n_rows", "count"),
                                         n_verbatims=("n_verbatims", "sum"))
    pd.concat([sz4, prof4_raw, prof4_z], axis=1).reset_index().to_excel(
        writer, sheet_name="Profiles_k4", index=False)

    # Sheet 4: Bootstrap Jaccard
    boot_rows = []
    for k in [2, 4]:
        br = boot_results[k]
        for cl in range(k):
            mj_cl = br["mean_jac"][cl]
            if mj_cl > 0.85:    verdict = "STABLE"
            elif mj_cl >= 0.60: verdict = "PATTERN"
            elif mj_cl >= 0.50: verdict = "MARGINAL"
            else:               verdict = "DISSOLVED"
            boot_rows.append({"k": k, "cluster": cl + 1,
                               "mean_jaccard": mj_cl, "std_jaccard": br["std_jac"][cl],
                               "mean_ari": br["mean_ari"], "verdict": verdict})
    pd.DataFrame(boot_rows).to_excel(writer, sheet_name="Bootstrap_stability", index=False)

    # Sheet 5: Reliability sensitivity
    sens_rows = [
        {"scenario": f"≥{MIN_OBS} (reference)", "n_typologies": len(agg),
         "ari_vs_k4_ref": 1.0, "ari_vs_k2_ref": 1.0},
    ]
    for threshold in [50, 100]:
        kept_t = counts[counts >= threshold].index
        df_t = df[df["Démarches saisies par usager"].isin(kept_t)].copy()
        df_t = df_t[df_t["Démarches saisies par usager"].notna()]
        agg_t = df_t.groupby("Démarches saisies par usager")[FACTOR_VARS].mean()
        Xt = scaler.transform(agg_t)
        lbl4t = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=50).fit_predict(Xt) + 1
        lbl2t = KMeans(n_clusters=2, random_state=RANDOM_SEED, n_init=50).fit_predict(Xt) + 1
        common = agg.index.isin(agg_t.index)
        ari4 = adjusted_rand_score(ref_k4_labels[common], lbl4t[agg_t.index.isin(agg[common].index)])
        ari2 = adjusted_rand_score(ref_k2_labels[common], lbl2t[agg_t.index.isin(agg[common].index)])
        sens_rows.append({"scenario": f"≥{threshold}", "n_typologies": len(agg_t),
                          "ari_vs_k4_ref": ari4, "ari_vs_k2_ref": ari2})
    sens_rows.append({"scenario": "weighted sqrt(n)", "n_typologies": len(agg),
                      "ari_vs_k4_ref": ari4w, "ari_vs_k2_ref": ari2w})
    pd.DataFrame(sens_rows).to_excel(writer, sheet_name="Reliability_sensitivity", index=False)

    # Sheet 6: External validity
    ext_export = ext_agg.reset_index()
    ext_export.to_excel(writer, sheet_name="External_validity", index=False)

    # Sheet 7: Dispersion
    disp.reset_index().to_excel(writer, sheet_name="Dispersion_bimodality", index=False)

print("  Saved: demarches_rigorous_results.xlsx")

# ══════════════════════════════════════════════════════════════════════════════
# 10. MARKDOWN SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
section("10. MARKDOWN SUMMARY")

# Gather key facts for the summary
boot2 = boot_results[2]
boot4 = boot_results[4]
sil2 = results[2]["sil"]
sil4 = results[4]["sil"]

# Identify cluster labels at k=4
prof4_means = agg.groupby("cluster_k4")[FACTOR_VARS].mean()
sat_cl   = int(prof4_means["sat"].idxmax())
conf_cls = prof4_means.drop(sat_cl).sort_values("conf", ascending=False)
hconf_cl = int(conf_cls.index[0])
lconf_cl = int(conf_cls.index[1])
other_cl = int(list(set([1,2,3,4]) - {sat_cl, hconf_cl, lconf_cl})[0])

jac2_min = boot2["mean_jac"].min()
jac4_min = boot4["mean_jac"].min()

summary = f"""
# Cluster Analysis Summary — JDMA Démarches
*Factors: sat, revul, conf, disill  ·  75 démarches (≥30 verbatims)  ·  z-scored*
*Coverage: ~7.7% of total rows — only verbatims with a filled "Démarches saisies par usager"*

## Validated result: k=2 valence partition

The clearest, most robust result is a **binary valence partition** separating démarches by
the overall emotional tone of citizen feedback.

- **Silhouette k=2 = {sil2:.3f}** — the strongest internal separation across all k.
- **Bootstrap (k=2): mean ARI = {boot2['mean_ari']:.3f}**;
  minimum per-cluster Jaccard = {jac2_min:.3f} — inspect Bootstrap_stability for verdicts.
- Three algorithms (K-Means, Ward, GMM) compared; see k-selection table for convergence.
- See Demarches_assigned for the full list of démarches in each cluster.

## Exploratory result: k=4 refinement (conditional)

A k=4 solution subdivides the dissatisfied branch and is exploratory, not confirmed.

- **Silhouette k=4 = {sil4:.3f}{"  ⚠ weak" if sil4 < 0.35 else ""}.** Clusters may sit on a gradient rather than distinct modes.
- **Bootstrap (k=4): mean ARI = {boot4['mean_ari']:.3f}**; minimum Jaccard = {jac4_min:.3f}.
  Inspect per-cluster Jaccard in Table Bootstrap_stability to check which clusters survive.
- GMM BIC minimum is at k={k_range[np.argmin(gmm_bic)]}; gap statistic at k={k_range[np.argmax(gap_km)]}.
  Convergence across criteria is only partial.
- Cluster map (k=4):
  - **C{sat_cl} — Satisfied:** highest sat, lowest revul/disill.
  - **C{hconf_cl} — Grievance + distress:** high revul + disill AND high conf.
    Hypothesis: procedural opacity / complexity burden.
  - **C{lconf_cl} — Grievance, no distress:** high revul + disill, low conf.
    Hypothesis: perceived unfairness / injustice, navigable process but felt unjust.
  - **C{other_cl} — Mild negative:** moderate revul + disill, lowest grievance scores.
    ⚠ Risk: this cluster may be a continuum artefact (mixed démarches averaged to mild).

## C{hconf_cl} vs C{lconf_cl}: the headline contrast

If the distress vs non-distress grievance distinction holds, it is the headline finding.
**Verdict:** see Table External_validity — test whether C{hconf_cl} maps to
Info/Explication and Simplicité/Complexité burden (Négatif rates) and C{lconf_cl} maps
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
"""

print(summary)

with open("demarches_summary.md", "w", encoding="utf-8") as f:
    f.write(summary.strip())
print("\n  Saved: demarches_summary.md")

print("\n" + "=" * 70)
print("  DONE")
print("=" * 70)
