import pandas as pd
import re
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.dates as mdates
import numpy as np



#%%

df = pd.read_excel("data/processed/emotionsfinal.xlsx", engine='openpyxl')
foo = pd.read_csv("data/processed/deberta_2026_05.csv", encoding="utf-8-sig")


classes = [
    "Angoisse", "Anxiété", "Bonheur", "Colère", "Déception", "Dégoût",
    "Dépit", "Enthousiasme", "Gratitude", "Indignation", "Inquiétude",
    "Plaisir", "Regret", "Réjouissance", "Tranquillité", "Sentiment d'injustice",
]
df1 = pd.concat([df, foo], ignore_index=True)
df1 = df1[["ID expérience", "Description"] + classes]


def clean_for_excel(val):
    if isinstance(val, str):
        return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', val)
    return val

df1.map(clean_for_excel).to_excel("data/processed/emotionsfinal.xlsx", index=False, engine="openpyxl")


raw = pd.read_csv("data/raw/2026_05_12_DITP.csv", sep=';', encoding='utf-8')
raw = raw.drop_duplicates()


df2 = df1.merge(raw, on="ID expérience", how="left")


df2['sat']    = df2[['Bonheur', 'Réjouissance', 'Enthousiasme', 'Plaisir', 'Gratitude', 'Tranquillité']].mean(axis=1)
df2['revul']  = df2[['Indignation', 'Colère', 'Dégoût', "Sentiment d'injustice", 'Dépit']].mean(axis=1)
df2['conf']   = df2[['Anxiété', 'Angoisse', 'Inquiétude']].mean(axis=1)
df2['disill'] = df2[['Déception', 'Regret']].mean(axis=1)


def tag_emotion(row):
    scores = {'satisfait': row['sat'], 'ecoeure': row['revul'], 'confus': row['conf'], 'desillusion': row['disill']}
    max_val = max(scores.values())
    if max_val < 0.1:
        return 'neutral'
    return max(scores, key=scores.get)

df2['tag'] = df2.apply(tag_emotion, axis=1)


#%%

mask = (df2["Date de publication"] >= "2025-04-01") & (df2["Date de publication"] < "2026-04-30")
new = df2[mask].copy()


tag_stats = pd.DataFrame({
    "count": new["tag"].value_counts(),
    "proportion": new["tag"].value_counts(normalize=True).round(3) * 100
})
print(tag_stats)


#%%
mask = (df2["Date de publication"] >= "2022-01-01")
foo = df2[mask].copy()

foo["Date de publication"] = pd.to_datetime(foo["Date de publication"], dayfirst=False, errors="coerce")
foo["Q"] = foo["Date de publication"].dt.to_period("Q")

pivot = (
    foo.groupby("Q")["tag"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
    .rename("proportion")
    .reset_index()
    .pivot(index="Q", columns="tag", values="proportion")
    .fillna(0)
)

pivot.index = pivot.index.astype(str)  # e.g. "2024Q3"

color_map = {
    "satisfait": "green",
    "desillusion": "blue",
    "ecoeure": "red",
    "confus": "orange",
    "neutral": "grey",
}

vline_label = "2024Q3"
vline_x = pivot.index.tolist().index(vline_label)

pivot.plot(kind="line", figsize=(14, 6), marker="o", markersize=3,
           color=[color_map[col] for col in pivot.columns])
plt.title("Proportion de chaque tag par trimestre")
plt.xlabel("Trimestre")
plt.ylabel("Proportion (%)")
plt.xticks(range(len(pivot.index)), pivot.index, rotation=45, ha="right")
plt.legend(title="Tag", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.axvline(x=vline_x, color="black", linestyle="--", linewidth=1)
plt.text(vline_x + 0.1, pivot.values.max() * 0.95, "Import dinum", fontsize=9, color="black")
plt.tight_layout()
plt.show()



#%%

id_cols = [c for c in df2.columns if c not in [
    'Intitulé structure 1', 'Intitulé structure 2', 'Intitulé structure  3',
    'Intitulé Typologie 1', 'Intitulé Typologie 2', 'Intitulé Typologie 3'
]]

df_struct = df2.melt(
    id_vars=id_cols,
    value_vars=['Intitulé structure 1', 'Intitulé structure 2', 'Intitulé structure  3'],
    value_name='structure'
).drop(columns='variable')

df_typo = df2.melt(
    id_vars=id_cols,
    value_vars=['Intitulé Typologie 1', 'Intitulé Typologie 2', 'Intitulé Typologie 3'],
    value_name='typologie'
).drop(columns='variable')

df3 = df_struct.assign(typologie=df_typo['typologie']).dropna(subset=['structure', 'typologie'])


df4 = df3.drop(columns=[
    'Pseudonyme usager', 'Posté comme',
    'ID typologie 1', 'Code Postal typologie 1', 'Pays Typologie  1', 'Canaux Typologie 1',
    'ID typologie 2', 'Code Postal typologie 2 ', 'Pays Typologie 2', 'Canaux Typologie 2 ',
    'ID typologie 3', 'Code Postal typologie 3 ', 'Pays Typologie 3', 'Canaux Typologie 3',
    'ID structure 1', 'Statut réponse structure  1', 'Réponse structure 1',
    'Evaluation utile réponse structure 1 par visiteurs',
    'Evaluation inutile réponse structure 1 par visiteurs',
    'Evaluation  réponse structure 1 par auteur', 'Actions structure 1',
    'ID structure 2', 'Statut réponse structure 2', 'Réponse structure 2',
    'Evaluation utile réponse structure 2 par visiteurs',
    'Evaluation inutile réponse structure 2 par visiteurs',
    'Evaluation  réponse structure 2 par auteur', 'Actions structure 2',
    'ID structure 3 ', 'Statut réponse structure 3', 'Réponse structure  3',
    'Evaluation utile réponse structure 3 par visiteurs',
    'Evaluation inutile réponse structure 3 par visiteurs',
    'Evaluation  réponse structure 3 par auteur', 'Actions structure 3',
    'Clé de tracking', 'Date de premiere réponse', 'Audio',
    'Taux de similarité réponse IA structure 1',
    'Taux de similarité réponse IA structure 2',
    'Taux de similarité réponse IA structure 3',
    'Écrit le', 'Description_y', 'Accessibilité', 'Information/Explication',
    'Relation', 'Réactivité', 'Simplicité/Complexité',
    'Expériences Similaires', 'Amélioration de service à considérer',
    'Tags Métiers'
])
#%%

foo = pd.read_excel("data/raw/structure_2026_05.xlsx", engine='openpyxl')

df4=df3.merge(foo, left_on='structure', right_on='Intitulé de la structure', how='left')


reseau_stats = (
    df4.groupby('Reseau', dropna=False)
    .size()
    .reset_index(name='n')
    .assign(pct=lambda x: (x['n'] / x['n'].sum() * 100).round(2))
    .sort_values('n', ascending=False)
)


#%%

df4["Reseau"].value_counts()

tags = ['satisfait', 'ecoeure', 'confus', 'desillusion', 'neutral']

colors = {
    'satisfait':  'green',
    'ecoeure':    'red',
    'confus':     'orange',
    'desillusion':'steelblue',
    'neutral':    'grey'
}

# ── Loop over each Reseau value ───────────────────────────────────────────────
for reseau in sorted(df4["Reseau"].dropna().unique()):

    subset = df4[df4["Reseau"] == reseau].copy()
    subset["Date de publication"] = pd.to_datetime(
        subset["Date de publication"], errors="coerce"
    )
    subset = subset[
        subset["Date de publication"].notna() &
        (subset["Date de publication"] >= "2025-05-01") &
        (subset["Date de publication"] < "2026-05-01") &
        subset["tag"].isin(tags)
    ].copy()

    if subset.empty:
        continue

    # ── Monthly counts ────────────────────────────────────────────────────────
    monthly_counts = (
        subset
        .groupby([
            pd.Grouper(key="Date de publication", freq="MS"),  # Month Start
            "tag"
        ])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=tags, fill_value=0)
    )

    # ── Monthly proportions ───────────────────────────────────────────────────
    monthly_prop = monthly_counts.div(monthly_counts.sum(axis=1), axis=0)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5))

    for tag in tags:
        ax.plot(
            monthly_prop.index,
            monthly_prop[tag],
            label=tag,
            color=colors[tag],
            linewidth=1.8
        )

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylabel("Monthly proportion")
    ax.set_xlabel("")
    ax.set_title(f"Emotion proportions — {reseau}", pad=12)
    ax.legend(title="Tag", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()

#%%
    # ── Aggregate over full period ────────────────────────────────────────────────
    #
    # reseaux_keep = [
    #     "France Titres-ANTS",
    #     "CNAV",
    #     "CNAM",
    #     "CAISSE NATIONALE DES ALLOCATIONS FAMILIALES",
    #     "DGGN",
    #     "INPI-Institut National de la Propriété Industrielle"
    # ]

    reseaux_keep = [
        "France Titres-ANTS",
        "CNAV",
        "DGFIP",
        "Direction des Français à l\'étranger et de l\'administration consulaire",
        "MI-ATE-national",
        "CNAM",
        "Services numériques du ministère de l\'Intérieur",
        "CAISSE NATIONALE DES ALLOCATIONS FAMILIALES",
        "DILA"

    ]


    totals = (
        df4[
            df4["Reseau"].isin(reseaux_keep) &
            df4["Date de publication"].notna() &
            (df4["Date de publication"] >= "2025-05-01") &
            (df4["Date de publication"] < "2026-05-01") &
            df4["tag"].isin(tags)
            ]
        .groupby(["Reseau", "tag"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=tags, fill_value=0)
    )

    mask = totals.sum(axis=1) >= 1000
    totals = totals[mask]
    props = totals.div(totals.sum(axis=1), axis=0)



    # ── Plot ──────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5))

    bottom = np.zeros(len(props))
    for tag in tags:
        ax.bar(
            props.index,
            props[tag],
            bottom=bottom,
            label=tag,
            color=colors[tag]
        )
        bottom += props[tag].values

    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylabel("Proportion")
    ax.set_xlabel("")
    ax.set_title("Proportion d'émotions par réseau (Avril 2025 – Avril 2026)", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Tag", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()