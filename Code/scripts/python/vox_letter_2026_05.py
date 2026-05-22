import pandas as pd
import re
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans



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


raw = pd.read_csv("data/raw/2026_05_08_DITP.csv", sep=';', encoding='utf-8')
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