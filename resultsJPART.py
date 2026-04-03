#%%
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D


#%%

df = pd.read_excel("Code/emotionsfinal.xlsx", engine='openpyxl')

#%%
df['F1'] = df[['Bonheur', 'Réjouissance', 'Plaisir', 'Gratitude', 'Enthousiasme', 'Tranquillité']].mean(axis=1)
df['F2'] = df[['Colère', 'Indignation', 'Dépit', 'Sentiment d\'injustice', 'Dégoût']].mean(axis=1)
df['F3'] = df[['Angoisse', 'Anxiété', 'Inquiétude']].mean(axis=1)
df['F4'] = df[['Déception', 'Regret']].mean(axis=1)

df = df.drop_duplicates()

#%% # --- Configuration ---
factors = {
    "F1": "F1",
    "F2": "F2",
    "F3": "F3",
    "F4": "F4"
}

#%%

fig, axes = plt.subplots(2, 2, figsize=(9, 7))
axes = axes.flatten()

for idx, (col, label) in enumerate(factors.items()):
    ax   = axes[idx]
    data = df[col].dropna()

    # Histogram (density)
    ax.hist(data, bins=50, density=True,
            color="#6baed6", edgecolor="white", alpha=0.7)

    # KDE
    kde  = gaussian_kde(data)
    x    = np.linspace(0, 1, 500)
    ax.plot(x, kde(x), color="#d73027", linewidth=0.8)

    # Mean and median lines
    ax.axvline(data.mean(),   color="#2ca25f", linestyle="--", linewidth=0.7)
    ax.axvline(data.median(), color="#fe9929", linestyle=":",  linewidth=0.7)

    # Formatting
    ax.set_title(label, fontweight="bold")
    ax.set_xlabel("Dimensional score (0-1)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

legend_elements = [
    Line2D([0], [0], color="#2ca25f", linestyle="--", linewidth=0.7, label="Mean"),
    Line2D([0], [0], color="#fe9929", linestyle=":",  linewidth=0.7, label="Mediane")
]

fig.legend(
    handles  = legend_elements,
    loc      = "lower center",
    ncol     = 2,
    fontsize = 9,
    frameon  = False,
    bbox_to_anchor = (0.5, -0.03)
)

fig.suptitle("Distribution of dimensional scores",
             fontweight="bold", fontsize=11)

plt.tight_layout()
plt.savefig("distribution_scores_factoriels.png", dpi=300, bbox_inches="tight")
plt.show()