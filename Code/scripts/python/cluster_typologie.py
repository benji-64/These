"""
Cluster analysis on JDMA_structure data
Unit of analysis: Typologie (aggregated means of emotion variables)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_PATH   = "/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/JDMA_structure_2026_05_08.xlsx"
MIN_OBS     = 30          # minimum rows per Typologie to be included
K_MIN, K_MAX = 2, 10     # range of k to evaluate
RANDOM_SEED = 42

EMOTION_VARS = ["sat", "revul", "conf", "disill"]

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("=" * 70)
print("CLUSTER ANALYSIS — JDMA Typologies")
print("=" * 70)

df = pd.read_excel(DATA_PATH)
print(f"\nRaw dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 2. Unique Typologie counts ─────────────────────────────────────────────────
print("\n── 2. Unique Typologie values ──────────────────────────────────────────")
counts = df["Intitulé typologie"].value_counts()
print(f"Total unique Typologies: {len(counts)}")
print("\nDistribution of row counts per Typologie:")
print(counts.describe().apply(lambda x: f"{x:,.1f}"))

print(f"\nTypologies by threshold:")
for threshold in [10, 20, 30, 50, 100]:
    n_keep = (counts >= threshold).sum()
    n_rows = df[df["Intitulé typologie"].isin(counts[counts >= threshold].index)].shape[0]
    pct_rows = n_rows / df.shape[0] * 100
    print(f"  >= {threshold:>3} rows: {n_keep:>3} typologies  ({n_rows:>7,} rows, {pct_rows:.1f}% of data)")

# ── 3. Filter and aggregate ────────────────────────────────────────────────────
print(f"\n── 3. Filtering (keeping typologies with >= {MIN_OBS} rows) ─────────────")
kept     = counts[counts >= MIN_OBS].index
removed  = counts[counts < MIN_OBS].index
print(f"Keeping : {len(kept)} typologies")
print(f"Removing: {len(removed)} typologies (too few observations)")

df_filt = df[df["Intitulé typologie"].isin(kept)].copy()
print(f"Rows retained: {df_filt.shape[0]:,} / {df.shape[0]:,} ({df_filt.shape[0]/df.shape[0]*100:.1f}%)")

# Aggregate to Typologie level (mean of emotion vars)
agg = df_filt.groupby("Intitulé typologie")[EMOTION_VARS].mean()
agg["n_obs"] = df_filt.groupby("Intitulé typologie").size()
print(f"\nAggregated matrix: {agg.shape[0]} typologies × {len(EMOTION_VARS)} emotion variables")

# ── 4. Standardise ────────────────────────────────────────────────────────────
print("\n── 4. Standardising emotion variables (zero mean, unit variance) ────────")
scaler = StandardScaler()
X = scaler.fit_transform(agg[EMOTION_VARS])
X_df = pd.DataFrame(X, index=agg.index, columns=EMOTION_VARS)

# ── 5. Finding optimal number of clusters ─────────────────────────────────────
print(f"\n── 5. Finding optimal k  (k = {K_MIN} … {K_MAX}) ───────────────────────────")
inertias, sil_scores, bic_approx = [], [], []

for k in range(K_MIN, K_MAX + 1):
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=20, max_iter=500)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels))
    # Approximate BIC: penalise for number of free parameters
    n, p = X.shape
    bic_approx.append(km.inertia_ + k * p * np.log(n))

k_range = list(range(K_MIN, K_MAX + 1))

# Best k by silhouette
best_k_sil = k_range[np.argmax(sil_scores)]
# Best k by BIC approximation
best_k_bic = k_range[np.argmin(bic_approx)]

print(f"{'k':>3}  {'Inertia':>12}  {'Silhouette':>10}  {'BIC approx':>12}")
print("-" * 42)
for i, k in enumerate(k_range):
    mark = " ◄" if k == best_k_sil else ""
    print(f"{k:>3}  {inertias[i]:>12,.1f}  {sil_scores[i]:>10.4f}  {bic_approx[i]:>12,.1f}{mark}")
print(f"\nBest k by silhouette score : {best_k_sil}")
print(f"Best k by BIC approximation: {best_k_bic}")

# ── 6. Final clustering (use silhouette-best k) ────────────────────────────────
FINAL_K = 3 #best_k_sil
print(f"\n── 6. Final K-Means clustering  (k = {FINAL_K}) ─────────────────────────")
km_final = KMeans(n_clusters=FINAL_K, random_state=RANDOM_SEED, n_init=50, max_iter=1000)
agg["cluster"] = km_final.fit_predict(X) + 1   # 1-indexed clusters
overall_sil = silhouette_score(X, km_final.labels_)
print(f"Overall silhouette score: {overall_sil:.4f}")

# ── 7. Cluster profiles ────────────────────────────────────────────────────────
print(f"\n── 7. Cluster profiles (unstandardised means) ──────────────────────────")
profiles = agg.groupby("cluster")[EMOTION_VARS].mean()
cluster_sizes = agg.groupby("cluster")["n_obs"].agg(["count", "sum"])
cluster_sizes.columns = ["n_typologies", "n_individual_obs"]

print("\nCluster sizes:")
print(cluster_sizes.to_string())

print("\nCluster mean profiles:")
pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)
print(profiles.T.to_string())

# Dominant / distinguishing emotion per cluster
print("\nTop 3 highest emotions per cluster (raw means):")
for cl in sorted(agg["cluster"].unique()):
    top3 = profiles.loc[cl].nlargest(3)
    vals = ", ".join(f"{e} ({v:.3f})" for e, v in top3.items())
    print(f"  Cluster {cl}: {vals}")

# ── 8. Typologies per cluster ─────────────────────────────────────────────────
print("\n── 8. Typologies assigned to each cluster ──────────────────────────────")
for cl in sorted(agg["cluster"].unique()):
    members = agg[agg["cluster"] == cl].sort_values("n_obs", ascending=False)
    top_members = members.head(10)
    print(f"\nCluster {cl}  ({len(members)} typologies, {members['n_obs'].sum():,} individual obs)")
    print(f"  {'Typologie':<60} {'n_obs':>8}")
    print("  " + "-" * 70)
    for typ, row in top_members.iterrows():
        print(f"  {typ:<60} {int(row['n_obs']):>8,}")
    if len(members) > 10:
        print(f"  … and {len(members) - 10} more")

# ── 9. Plots ──────────────────────────────────────────────────────────────────
print("\n── 9. Generating plots ─────────────────────────────────────────────────")
palette = sns.color_palette("tab10", FINAL_K)
CLUSTER_COLORS = {i+1: palette[i] for i in range(FINAL_K)}

fig = plt.figure(figsize=(22, 26))
fig.suptitle("Cluster Analysis — JDMA Typologies", fontsize=16, fontweight="bold", y=0.99)
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.5, wspace=0.35)

# ── 9a. Elbow + Silhouette ────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1b = ax1.twinx()
ax1.plot(k_range, inertias, "o-", color="steelblue", linewidth=2, label="Inertia")
ax1b.plot(k_range, sil_scores, "s--", color="darkorange", linewidth=2, label="Silhouette")
ax1.axvline(FINAL_K, color="red", linestyle=":", linewidth=1.5, label=f"k={FINAL_K}")
ax1.set_xlabel("Number of clusters k")
ax1.set_ylabel("Inertia (WSS)", color="steelblue")
ax1b.set_ylabel("Silhouette score", color="darkorange")
ax1.set_title("Elbow & Silhouette vs. k")
lines1, lab1 = ax1.get_legend_handles_labels()
lines2, lab2 = ax1b.get_legend_handles_labels()
ax1.legend(lines1 + lines2, lab1 + lab2, fontsize=8)

# ── 9b. BIC approximation ────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(k_range, bic_approx, "D-", color="purple", linewidth=2)
ax2.axvline(FINAL_K, color="red", linestyle=":", linewidth=1.5, label=f"k={FINAL_K}")
ax2.set_xlabel("Number of clusters k")
ax2.set_ylabel("BIC (approx.)")
ax2.set_title("BIC approximation vs. k")
ax2.legend(fontsize=8)

# ── 9c. Silhouette plot ───────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, :])
sil_vals = silhouette_samples(X, km_final.labels_)
y_lower = 10
for cl in range(1, FINAL_K + 1):
    cl_sil = np.sort(sil_vals[km_final.labels_ == cl - 1])
    size = cl_sil.shape[0]
    y_upper = y_lower + size
    ax3.fill_betweenx(np.arange(y_lower, y_upper), 0, cl_sil,
                      facecolor=CLUSTER_COLORS[cl], alpha=0.8, label=f"Cluster {cl}")
    ax3.text(-0.05, y_lower + size / 2, str(cl), fontsize=8, va="center", fontweight="bold")
    y_lower = y_upper + 5
ax3.axvline(overall_sil, color="red", linestyle="--", linewidth=1.5,
            label=f"Mean = {overall_sil:.3f}")
ax3.set_xlabel("Silhouette coefficient")
ax3.set_ylabel("Typologies (grouped by cluster)")
ax3.set_title(f"Silhouette plot — k={FINAL_K}  (overall score = {overall_sil:.4f})")
ax3.legend(loc="upper right", fontsize=8, ncol=2)

# ── 9d. Radar / spider chart ─────────────────────────────────────────────────
# Normalise profiles 0-1 for radar
profile_norm = (profiles - profiles.min()) / (profiles.max() - profiles.min())
N = len(EMOTION_VARS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

ax_radar = fig.add_subplot(gs[2, :], polar=True)
for cl in sorted(agg["cluster"].unique()):
    vals = profile_norm.loc[cl].tolist()
    vals += vals[:1]
    ax_radar.plot(angles, vals, "-o", linewidth=2, markersize=4,
                  color=CLUSTER_COLORS[cl], label=f"Cluster {cl}")
    ax_radar.fill(angles, vals, alpha=0.08, color=CLUSTER_COLORS[cl])
ax_radar.set_xticks(angles[:-1])
labels_short = EMOTION_VARS
ax_radar.set_xticklabels(labels_short, fontsize=8)
ax_radar.set_title("Emotion profiles per cluster\n(min-max normalised)", pad=20)
ax_radar.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=9)

# ── 9e. Heatmap of cluster profiles (standardised) ───────────────────────────
ax5 = fig.add_subplot(gs[3, :])
centers_df = pd.DataFrame(
    scaler.inverse_transform(km_final.cluster_centers_),
    columns=EMOTION_VARS,
    index=[f"Cluster {i+1}" for i in range(FINAL_K)]
)
sns.heatmap(
    centers_df,
    ax=ax5,
    cmap="RdYlGn",
    annot=True,
    fmt=".3f",
    linewidths=0.4,
    cbar_kws={"shrink": 0.6, "label": "Mean value (original scale)"}
)
ax5.set_title("Cluster centroids — emotion variables (original scale)")
ax5.set_xlabel("")
ax5.set_ylabel("")
plt.setp(ax5.get_xticklabels(), rotation=30, ha="right", fontsize=8)

plt.savefig("cluster_typologie_satdisill_results.png", dpi=150, bbox_inches="tight")
print("  Saved: cluster_typologie_satdisill_results.png")

# ── 10. Export results ────────────────────────────────────────────────────────
print("\n── 10. Exporting results ───────────────────────────────────────────────")

# Typologies with cluster assignment
out_typo = agg.reset_index()[["Intitulé typologie", "n_obs", "cluster"] + EMOTION_VARS]
out_typo = out_typo.sort_values(["cluster", "n_obs"], ascending=[True, False])

# Original rows with cluster label
cluster_map = agg["cluster"].to_dict()
df_filt["cluster"] = df_filt["Intitulé typologie"].map(cluster_map)

with pd.ExcelWriter("cluster_typologie_satdisill_results.xlsx", engine="openpyxl") as writer:
    out_typo.to_excel(writer, sheet_name="Typologies_clusters", index=False)
    profiles.reset_index().to_excel(writer, sheet_name="Cluster_profiles", index=False)
    cluster_sizes.reset_index().to_excel(writer, sheet_name="Cluster_sizes", index=False)

print("  Saved: cluster_typologie_satdisill_results.xlsx")

print("\n" + "=" * 70)
print(f"DONE  —  {FINAL_K} clusters identified across {len(agg)} typologies")
print("=" * 70)
