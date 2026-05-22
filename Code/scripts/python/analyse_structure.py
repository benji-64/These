#%%
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np



#%%

df = pd.read_excel("data/processed/emotionsfinal.xlsx", engine='openpyxl')
raw = pd.read_csv("data/raw/2026_05_12_DITP.csv", sep=';', encoding='utf-8')

raw = raw.drop_duplicates()

df1 = df.merge(raw, on='ID expérience', how='left')

df1['sat']    = df1[['Bonheur', 'Réjouissance', 'Enthousiasme', 'Plaisir', 'Gratitude', 'Tranquillité']].mean(axis=1)
df1['revul']  = df1[['Indignation', 'Colère', 'Dégoût', "Sentiment d'injustice", 'Dépit']].mean(axis=1)
df1['conf']   = df1[['Anxiété', 'Angoisse', 'Inquiétude']].mean(axis=1)
df1['disill'] = df1[['Déception', 'Regret']].mean(axis=1)


def tag_emotion(row):
    scores = {'satisfait': row['sat'], 'ecoeure': row['revul'], 'confus': row['conf'], 'desillusion': row['disill']}
    max_val = max(scores.values())
    if max_val < 0.1:
        return 'neutral'
    return max(scores, key=scores.get)

df1['tag'] = df1.apply(tag_emotion, axis=1)

#%%

df1['Date de publication'] = pd.to_datetime(df1['Date de publication'])
df1['month'] = df1['Date de publication'].dt.to_period('M')

monthly_tag_prop = (
    df1.groupby(['month', 'tag']).size().unstack(fill_value=0)
       .pipe(lambda x: x.div(x.sum(axis=1), axis=0))
)
monthly_tag_prop.index = monthly_tag_prop.index.to_timestamp()

tags = ['satisfait', 'ecoeure', 'confus', 'desillusion', 'neutral']
colors = {'satisfait': 'green', 'ecoeure': 'red', 'confus': 'orange', 'desillusion': 'steelblue', 'neutral': 'grey'}

fig, ax = plt.subplots(figsize=(12, 5))
for tag in tags:
    if tag in monthly_tag_prop.columns:
        ax.plot(monthly_tag_prop.index, monthly_tag_prop[tag], marker='o', markersize=3, label=tag, color=colors[tag])

ax.set_title("Time evolution of tag proportions", fontsize=13)
ax.set_xlabel("Date de publication")
ax.set_ylabel("Proportion")
ax.set_ylim(0, 1)
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.show()




#%%

id_cols = [c for c in df1.columns if c not in [
    'Intitulé structure 1', 'Intitulé structure 2', 'Intitulé structure  3',
    'Intitulé Typologie 1', 'Intitulé Typologie 2', 'Intitulé Typologie 3'
]]

df_struct = df1.melt(
    id_vars=id_cols,
    value_vars=['Intitulé structure 1', 'Intitulé structure 2', 'Intitulé structure  3'],
    value_name='structure'
).drop(columns='variable')

df_typo = df1.melt(
    id_vars=id_cols,
    value_vars=['Intitulé Typologie 1', 'Intitulé Typologie 2', 'Intitulé Typologie 3'],
    value_name='typologie'
).drop(columns='variable')

df2 = df_struct.assign(typologie=df_typo['typologie']).dropna(subset=['structure', 'typologie'])


df3 = df2.drop(columns=[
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

conditions = [
    df4['structure'].str.contains("FranceRenov", na=False),
    df4['structure'] == 'stationnement.gouv.fr',
    df4['structure'].str.contains('BPCO', na=False),
    df4['structure'].str.contains(r'\(SIP\)', na=False),
    df4['structure'].str.contains(r'\(SIE\)', na=False),
    df4['structure'].str.contains('SIP-SIE', na=False),
    df4['structure'].str.contains('Trésorerie amendes', na=False),
    df4['structure'].str.contains('Trésorerie', na=False),
    df4['structure'].str.contains("Relais d'accès au droit Tribunal Administratif", na=False),
    df4['structure'].str.contains('Maison de la justice et du droit', na=False),
    df4['structure'].str.contains("Point d'Accès au Droit du Tribunal Judiciaire", na=False),
    df4['structure'].str.contains("Point d'Accès au Droit", na=False),
    df4['structure'].str.contains("Point d'accès au droit", na=False),
    df4['structure'].str.contains("Relais d'accès au droit", na=False),
    df4['structure'].str.contains(r'Service  de publicité foncière \(SPF\)', na=False),
    df4['structure'].str.contains('Service de publicité foncière', na=False),
    df4['structure'].str.contains('Service Départemental des Impôts Foncier', na=False),
    df4['structure'].str.contains('Centre des Impôts Foncier', na=False),
    df4['structure'].str.contains('timbres.impots.gouv.fr', na=False),
]

values = [
    'ANAH', 'DGFIP', 'DGGN', 'DGFIP', 'DGFIP', 'DGFIP',
    'DGFIP', 'DGFIP',
    'SADJAV', 'SADJAV', 'SADJAV', 'SADJAV', 'SADJAV', 'SADJAV',
    'DGFIP', 'DGFIP', 'DGFIP', 'DGFIP', 'DGFIP',
]


df4['Reseau'] = np.select(conditions, values, default=df4['Reseau'])





values_to_propagate = {'ANAH', 'MTE-MCTRCT', 'DGFIP', 'CIPAV', 'CNAV', 'CNAM', 'DGCCRF', 'CCSP', 'CCMSA', 'AGIRC-ARRCO'}
mask = df4['typologie'].isin(values_to_propagate)
df4['Reseau'] = np.where(mask, df4['typologie'], df4['Reseau'])




typo=pd.DataFrame(df4.loc[df4['Reseau'] == 'Hors-structures', 'typologie'].unique(), columns=['typologie'])


typo_to_reseau = df4.set_index('Intitulé de la typologie')['Reseau'].to_dict()

mask = df4['Reseau'] == 'Hors-structures'
df4.loc[mask, 'Reseau'] = df4.loc[mask, 'typologie'].map(typo_to_reseau).fillna('Hors-structures')



typo = (
    df4.loc[df4['Reseau'] == 'Hors-structures', 'typologie']
    .value_counts()
    .reset_index()
)
typo.columns = ['typologie', 'n']



df4.loc[df4['typologie'] == 'ETABLISSEMENT HOSPITALIER', 'Reseau'] = 'Education nationale – Ecoles et établissements scolaires'
df4.loc[df4['typologie'] == 'POLICE NATIONALE', 'Reseau'] = 'POLICE NATIONALE'
df4.loc[df4['typologie'] == 'Le 3939', 'Reseau'] = 'DILA'
df4.loc[df4['typologie'] == 'Parrainage.refugies.info', 'Reseau'] = "Services numériques du ministère de l\'Intérieur"
df4.loc[df4['typologie'] == 'Mon Compte Formation', 'Reseau'] = 'SGMAS'
df4.loc[df4['typologie'] == 'Education nationale - établissements scolaires', 'Reseau'] = 'Education nationale - établissements scolaires'
df4.loc[df4['typologie'] == 'Agence France Travail spécialisée', 'Reseau'] = 'DIRECTION GENERALE-FRANCE TRAVAIL'
df4.loc[df4['typologie'] == 'Oups.gouv.fr', 'Reseau'] = 'DITP'
df4.loc[df4['typologie'] == 'Fiscalité', 'Reseau'] = 'Direction générale des douanes et droits indirects'

reseau_stats = (
    df4.groupby('Reseau', dropna=False)
    .size()
    .reset_index(name='n')
    .assign(pct=lambda x: (x['n'] / x['n'].sum() * 100).round(2))
    .sort_values('n', ascending=False)
)



reseau_stats.to_excel("data/processed/reseau_stats.xlsx", index=False)

#%%

ROLLING_WEEKS = 12

tags = ['satisfait', 'ecoeure', 'confus', 'desillusion', 'neutral']

colors = {
    'satisfait':  'green',
    'ecoeure':    'red',
    'confus':     'orange',
    'desillusion':'steelblue',
    'neutral':    'grey'
}

# ── Prepare subset ────────────────────────────────────────────────────────────
ants = df4[df4["Reseau"] == "France Titres-ANTS"].copy()
ants["Date de publication"] = pd.to_datetime(
    ants["Date de publication"], errors="coerce"
)
ants = ants[
    ants["Date de publication"].notna() &
    (ants["Date de publication"] >= "2023-01-01") &
    ants["tag"].isin(tags)
].copy()

# ── Weekly counts (Monday-anchored weeks) ─────────────────────────────────────
weekly_counts = (
    ants
    .groupby([
        pd.Grouper(key="Date de publication", freq="W-MON"),
        "tag"
    ])
    .size()
    .unstack(fill_value=0)          # wide: rows = weeks, cols = tags
    .reindex(columns=tags, fill_value=0)
)

# ── Rolling sum on counts, THEN proportions ───────────────────────────────────
# Rolling a proportion series directly gives (avg of ratios), not (ratio of sums).
rolled = weekly_counts.rolling(window=ROLLING_WEEKS, min_periods=1).sum()
rolled_prop = rolled.div(rolled.sum(axis=1), axis=0)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))

for tag in tags:
    ax.plot(
        rolled_prop.index,
        rolled_prop[tag],
        label=tag,
        color=colors[tag],
        linewidth=1.8
    )

ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylabel("12-week rolling proportion")
ax.set_xlabel("")
ax.set_title(
    f"Emotion proportions — France Titres-ANTS (lissé sur 12 semaines)",
    pad=12
)
ax.legend(title="Tag", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()


#%%


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages

ROLLING_WEEKS = 12
MIN_TOTAL_OBS = 1000

tags = ['satisfait', 'ecoeure', 'confus', 'desillusion', 'neutral']
colors = {
    'satisfait':   'green',
    'ecoeure':     'red',
    'confus':      'orange',
    'desillusion': 'steelblue',
    'neutral':     'grey'
}

# ── Preprocessing ─────────────────────────────────────────────────────────────
df4["Date de publication"] = pd.to_datetime(
    df4["Date de publication"], errors="coerce"
)

base = df4[
    df4["Date de publication"].notna() &
    (df4["Date de publication"] >= "2023-01-01") &
    df4["tag"].isin(tags)
].copy()

# Filter to réseaux with > 1000 rows BEFORE the date filter matters less —
# count on the full base (post-2023) since that's the analysis window
reseau_counts = base["Reseau"].value_counts()
eligible = reseau_counts[reseau_counts >= MIN_TOTAL_OBS].index.tolist()
eligible = sorted(eligible)
print(f"{len(eligible)} réseaux with ≥ {MIN_TOTAL_OBS} observations")

# ── PDF, one figure per réseau ────────────────────────────────────────────────


for reseau in eligible:
    subset = base[base["Reseau"] == reseau]

    weekly_counts = (
        subset
        .groupby([pd.Grouper(key="Date de publication", freq="W-MON"), "tag"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=tags, fill_value=0)
    )

    rolled = weekly_counts.rolling(window=ROLLING_WEEKS, min_periods=1).sum()
    row_totals = rolled.sum(axis=1)
    valid = row_totals > 0
    rolled_prop = rolled[valid].div(row_totals[valid], axis=0)

    fig, ax = plt.subplots(figsize=(13, 5))

    for tag in tags:
        ax.plot(rolled_prop.index, rolled_prop[tag],
                color=colors[tag], linewidth=1.8, label=tag)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylabel("12-week rolling proportion")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        f"{reseau}  (n={len(subset):,})",
        pad=10, fontsize=11
    )
    ax.text(0.01, 0.97, f"n={len(subset):,}", transform=ax.transAxes,
            fontsize=8, va='top', color='grey')
    ax.legend(title="Tag", bbox_to_anchor=(1.02, 1),
              loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    plt.show()
    plt.close(fig)


#%%

faa = (
    df4[df4['Reseau'].isna()]['structure']
    .value_counts(dropna=False)
    .reset_index()
    .rename(columns={'index': 'structure', 'structure': 'n'})
)


#%%

print(df2['structure'].nunique())
print(df2['structure'].value_counts())
print(df2['structure'].value_counts(normalize=True).mul(100).round(2))





counts = df2['structure'].value_counts()
pct = df2['structure'].value_counts(normalize=True).mul(100).round(2)
n_distinct = df2['structure'].nunique()

stats = pd.DataFrame({'Structure': counts.index, 'N': counts.values, '%': pct.values})

wb = Workbook()
ws = wb.active
ws.title = "Structure"

header_font = Font(name='Arial', bold=True, color='FFFFFF', size=11)
header_fill = PatternFill('solid', start_color='2F5496')
cell_font = Font(name='Arial', size=10)
alt_fill = PatternFill('solid', start_color='DCE6F1')
center = Alignment(horizontal='center', vertical='center')
left = Alignment(horizontal='left', vertical='center')
thin = Side(style='thin', color='BFBFBF')
border = Border(left=thin, right=thin, top=thin, bottom=thin)

ws.merge_cells('A1:C1')
ws['A1'] = f"Distribution des structures (n distinct = {n_distinct})"
ws['A1'].font = Font(name='Arial', bold=True, size=12)
ws['A1'].alignment = center

headers = ['Structure', 'N', '%']
for col, h in enumerate(headers, 1):
    cell = ws.cell(row=2, column=col, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = center
    cell.border = border

for i, row in enumerate(stats.itertuples(index=False), start=3):
    fill = alt_fill if i % 2 == 0 else None
    for col, val in enumerate([row.Structure, row.N, row._2], start=1):
        cell = ws.cell(row=i, column=col, value=val)
        cell.font = cell_font
        cell.border = border
        cell.alignment = left if col == 1 else center
        if fill:
            cell.fill = fill

total_row = len(stats) + 3
ws.cell(row=total_row, column=1, value='TOTAL').font = Font(name='Arial', bold=True, size=10)
ws.cell(row=total_row, column=2, value=f'=SUM(B3:B{total_row-1})').font = Font(name='Arial', bold=True, size=10)
ws.cell(row=total_row, column=3, value=f'=SUM(C3:C{total_row-1})').font = Font(name='Arial', bold=True, size=10)

ws.column_dimensions['A'].width = 45
ws.column_dimensions['B'].width = 12
ws.column_dimensions['C'].width = 12

wb.save("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/processed/structure_stats.xlsx")


#%%

print(df2['typo'].nunique())
print(df2['typo'].value_counts())
print(df2['typo'].value_counts(normalize=True).mul(100).round(2))



counts = df2['typo'].value_counts()
pct = df2['typo'].value_counts(normalize=True).mul(100).round(2)
n_distinct = df2['typo'].nunique()

stats = pd.DataFrame({'Typologie': counts.index, 'N': counts.values, '%': pct.values})

wb = Workbook()
ws = wb.active
ws.title = "Typologies"

header_font = Font(name='Arial', bold=True, color='FFFFFF', size=11)
header_fill = PatternFill('solid', start_color='2F5496')
cell_font = Font(name='Arial', size=10)
alt_fill = PatternFill('solid', start_color='DCE6F1')
center = Alignment(horizontal='center', vertical='center')
left = Alignment(horizontal='left', vertical='center')
thin = Side(style='thin', color='BFBFBF')
border = Border(left=thin, right=thin, top=thin, bottom=thin)

ws.merge_cells('A1:C1')
ws['A1'] = f"Distribution des typologies (n distinct = {n_distinct})"
ws['A1'].font = Font(name='Arial', bold=True, size=12)
ws['A1'].alignment = center

headers = ['Typologie', 'N', '%']
for col, h in enumerate(headers, 1):
    cell = ws.cell(row=2, column=col, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = center
    cell.border = border

for i, row in enumerate(stats.itertuples(index=False), start=3):
    fill = alt_fill if i % 2 == 0 else None
    for col, val in enumerate([row.Typologie, row.N, row._2], start=1):
        cell = ws.cell(row=i, column=col, value=val)
        cell.font = cell_font
        cell.border = border
        cell.alignment = left if col == 1 else center
        if fill:
            cell.fill = fill

total_row = len(stats) + 3
ws.cell(row=total_row, column=1, value='TOTAL').font = Font(name='Arial', bold=True, size=10)
ws.cell(row=total_row, column=2, value=f'=SUM(B3:B{total_row-1})').font = Font(name='Arial', bold=True, size=10)
ws.cell(row=total_row, column=3, value=f'=SUM(C3:C{total_row-1})').font = Font(name='Arial', bold=True, size=10)

ws.column_dimensions['A'].width = 45
ws.column_dimensions['B'].width = 12
ws.column_dimensions['C'].width = 12

wb.save("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/processed/typo_stats.xlsx")

#%%

df3 = df2[df2['typo'].map(df2['typo'].value_counts()) > 3000].copy()

#%%

df3['Date de publication'] = pd.to_datetime(df3['Date de publication'])
df3['month'] = df3['Date de publication'].dt.to_period('M')

monthly = df3.groupby(['month', 'typo']).size().unstack(fill_value=0)
monthly.index = monthly.index.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
for col in monthly.columns:
    ax.plot(monthly.index, monthly[col], marker='o', markersize=3, label=col)

ax.set_title("Évolution mensuelle des typologies", fontsize=13)
ax.set_xlabel("Mois")
ax.set_ylabel("Nombre de verbatims")
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
ax.set_ylim(0, 1000)
plt.tight_layout()
plt.show()


#%%

df3['sat']    = df3[['Bonheur', 'Réjouissance', 'Enthousiasme', 'Plaisir', 'Gratitude', 'Tranquillité']].mean(axis=1)
df3['revul']  = df3[['Indignation', 'Colère', 'Dégoût', "Sentiment d'injustice", 'Dépit']].mean(axis=1)
df3['conf']   = df3[['Anxiété', 'Angoisse', 'Inquiétude']].mean(axis=1)
df3['disill'] = df3[['Déception', 'Regret']].mean(axis=1)


#%%

df3['Date de publication'] = pd.to_datetime(df3['Date de publication'])
df3['month'] = df3['Date de publication'].dt.to_period('M')
df3['trimestre'] = df3['Date de publication'].dt.to_period('Q')


typos = df3['typo'].unique()
tags = ['satisfait', 'ecoeure', 'confus', 'desillusion', 'neutral']
colors = {'satisfait': 'green', 'ecoeure': 'red', 'confus': 'orange', 'desillusion': 'steelblue', 'neutral': 'grey'}

for typo in typos:
    sub = df3[df3['typo'] == typo]
    monthly = sub.groupby(['trimestre', 'tag']).size().unstack(fill_value=0)
    monthly.index = monthly.index.to_timestamp()
    monthly = monthly.div(monthly.sum(axis=1), axis=0)  # proportions

    fig, ax = plt.subplots(figsize=(12, 5))
    for tag in tags:
        if tag in monthly.columns:
            ax.plot(monthly.index, monthly[tag], marker='o', markersize=3, label=tag, color=colors[tag])

    ax.set_title(f"{typo}", fontsize=12)
    ax.set_xlabel("Trimestres")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.show()

#%%

for typo in typos:
    sub = df3[df3['typo'] == typo]
    tag_counts = sub['tag'].value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(tag_counts, labels=tag_counts.index, colors=[colors[t] for t in tag_counts.index],
           autopct='%1.1f%%', startangle=90)
    ax.set_title(f"{typo}", fontsize=11)
    plt.tight_layout()
    plt.show()


#%%

df3 = df2[df2['typo'].map(df2['typo'].value_counts()) > 30].copy()


# Mean scores per typo
typo_profiles = df3.groupby('typo')[['sat', 'revul', 'conf', 'disill']].mean()

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(typo_profiles)

# Find optimal k with elbow method
inertias = []
for k in range(1, min(len(typo_profiles), 10)):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    inertias.append(km.inertia_)

plt.plot(range(1, len(inertias)+1), inertias, marker='o')
plt.xlabel('Nombre de clusters')
plt.ylabel('Inertie')
plt.title('Méthode du coude')
plt.show()

#%%

k = 3  # adjust based on elbow
km = KMeans(n_clusters=k, random_state=42)
typo_profiles['cluster'] = km.fit_predict(X)
print(typo_profiles)

typo_profiles.to_excel("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/outputs/tables/typo_cluster3.xlsx")


#%%

print(df2['typo'].nunique())
print(df2['typo'].value_counts())

df_mlm = df2[df2['typo'].map(df2['typo'].value_counts()) > 30].copy()

# Python — export
df_mlm.to_csv("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/processed/df_mlm.csv", index=False)