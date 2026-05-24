import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── 1. Load & merge emotion scores ──────────────────────────────────────────
emotions = pd.read_excel("../../data/processed/emotionsfinal.xlsx", engine="openpyxl")
deberta  = pd.read_csv("../../data/processed/deberta_2026_05.csv", encoding="utf-8-sig")

classes = [
    "Angoisse", "Anxiété", "Bonheur", "Colère", "Déception", "Dégoût",
    "Dépit", "Enthousiasme", "Gratitude", "Indignation", "Inquiétude",
    "Plaisir", "Regret", "Réjouissance", "Tranquillité", "Sentiment d'injustice",
]

df = (
    pd.concat([emotions, deberta], ignore_index=True)
    [["ID expérience", "Description"] + classes]
    .drop_duplicates(subset="ID expérience")
)

# ── 2. Merge with raw DITP for metadata ─────────────────────────────────────
raw = pd.read_csv("../../data/raw/2026_05_12_DITP.csv", sep=";", encoding="utf-8")
raw = raw.drop_duplicates(subset="ID expérience")

KEEP_META = [
    "ID expérience", "Date de publication",
    "Intitulé Typologie 1", "Intitulé Typologie 2", "Intitulé Typologie 3",
]
df = df.merge(raw[KEEP_META], on="ID expérience", how="left")

# ── 3. Composite emotion scores ──────────────────────────────────────────────
df["sat"]    = df[["Bonheur", "Réjouissance", "Enthousiasme", "Plaisir", "Gratitude", "Tranquillité"]].mean(axis=1)
df["revul"]  = df[["Indignation", "Colère", "Dégoût", "Sentiment d'injustice", "Dépit"]].mean(axis=1)
df["conf"]   = df[["Anxiété", "Angoisse", "Inquiétude"]].mean(axis=1)
df["disill"] = df[["Déception", "Regret"]].mean(axis=1)

# ── 4. Tag ───────────────────────────────────────────────────────────────────
score_cols = {"sat": "sat", "revul": "revul", "conf": "conf", "disill": "disill"}

def assign_tag(row):
    scores = {k: row[v] for k, v in score_cols.items()}
    max_val = max(scores.values())
    return "Neutre" if max_val < 0.01 else max(scores, key=scores.get)

df["Tag"] = df.apply(assign_tag, axis=1)

# ── 5. Explode Typologies into a single column ───────────────────────────────
TYPO_COLS = ["Intitulé Typologie 1", "Intitulé Typologie 2", "Intitulé Typologie 3"]
id_cols = [c for c in df.columns if c not in TYPO_COLS]

df_typo = (
    df.melt(id_vars=id_cols, value_vars=TYPO_COLS, value_name="Typologie")
    .drop(columns="variable")
    .dropna(subset=["Typologie"])
)

# ── 6. Filter France Titres – ANTS ───────────────────────────────────────────
ants = df_typo[df_typo["Typologie"] == "France Titres - ANTS"].copy()
ants["Date de publication"] = pd.to_datetime(ants["Date de publication"], dayfirst=False, errors="coerce")
ants = ants.dropna(subset=["Date de publication"])

# ── 7. Build proportion tables ───────────────────────────────────────────────
TAG_ORDER = ["sat", "revul", "conf", "disill", "Neutre"]

def make_pivot(series_period):
    pivot = (
        ants.assign(_period=series_period)
        .groupby("_period")["Tag"]
        .value_counts(normalize=True)
        .mul(100).round(2)
        .rename("proportion")
        .reset_index()
        .pivot(index="_period", columns="Tag", values="proportion")
        .fillna(0)
    )
    # Reorder columns to canonical tag order (keep any extras at end)
    ordered = [t for t in TAG_ORDER if t in pivot.columns]
    extra   = [c for c in pivot.columns if c not in TAG_ORDER]
    pivot   = pivot[ordered + extra]
    pivot.index = pivot.index.astype(str)
    pivot.index.name = None
    pivot.columns.name = None
    return pivot

week_period  = ants["Date de publication"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
month_period = ants["Date de publication"].dt.to_period("M").astype(str)
trim_period  = ants["Date de publication"].dt.to_period("Q").astype(str)

pivot_week  = make_pivot(week_period)
pivot_month = make_pivot(month_period)
pivot_trim  = make_pivot(trim_period)

# ── 8. Write Excel ───────────────────────────────────────────────────────────
TAG_COLORS = {
    "sat":    "C6EFCE",  # light green
    "revul":  "FFC7CE",  # light red
    "conf":   "FFEB9C",  # light orange
    "disill": "BDD7EE",  # light blue
    "Neutre": "D9D9D9",  # grey
}
HEADER_FILL = PatternFill("solid", fgColor="4472C4")
HEADER_FONT = Font(bold=True, color="FFFFFF", name="Arial", size=10)
DATA_FONT   = Font(name="Arial", size=10)
TOTAL_FONT  = Font(bold=True, name="Arial", size=10)
CENTER      = Alignment(horizontal="center", vertical="center")
thin        = Side(style="thin", color="BFBFBF")
BORDER      = Border(left=thin, right=thin, top=thin, bottom=thin)


def write_pivot_sheet(wb, sheet_name, pivot, period_label):
    ws = wb.create_sheet(title=sheet_name)
    tags = list(pivot.columns)
    n_tags = len(tags)

    # Header row
    ws.cell(1, 1, period_label).font = HEADER_FONT
    ws.cell(1, 1).fill = HEADER_FILL
    ws.cell(1, 1).alignment = CENTER
    ws.cell(1, 1).border = BORDER

    for col_idx, tag in enumerate(tags, start=2):
        cell = ws.cell(1, col_idx, tag)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER

    total_col = n_tags + 2
    ws.cell(1, total_col, "Total").font = HEADER_FONT
    ws.cell(1, total_col).fill = HEADER_FILL
    ws.cell(1, total_col).alignment = CENTER
    ws.cell(1, total_col).border = BORDER

    # Data rows
    for row_idx, (period, row) in enumerate(pivot.iterrows(), start=2):
        ws.cell(row_idx, 1, period).font = DATA_FONT
        ws.cell(row_idx, 1).border = BORDER

        for col_idx, tag in enumerate(tags, start=2):
            val = row[tag]
            cell = ws.cell(row_idx, col_idx, val)
            cell.number_format = "0.00"
            cell.font = DATA_FONT
            cell.alignment = CENTER
            cell.border = BORDER
            color = TAG_COLORS.get(tag)
            if color:
                cell.fill = PatternFill("solid", fgColor=color)

        # Total formula
        first_data_col = get_column_letter(2)
        last_data_col  = get_column_letter(n_tags + 1)
        total_cell = ws.cell(row_idx, total_col)
        total_cell.value = f"=SUM({first_data_col}{row_idx}:{last_data_col}{row_idx})"
        total_cell.number_format = "0.00"
        total_cell.font = TOTAL_FONT
        total_cell.alignment = CENTER
        total_cell.border = BORDER

    # Column widths
    ws.column_dimensions["A"].width = 18
    for col_idx in range(2, total_col + 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = 14

    ws.freeze_panes = "B2"


wb = Workbook()
wb.remove(wb.active)
write_pivot_sheet(wb, "Par semaine",    pivot_week,  "Semaine")
write_pivot_sheet(wb, "Par mois",       pivot_month, "Mois")
write_pivot_sheet(wb, "Par trimestre",  pivot_trim,  "Trimestre")

out_path = "../../data/processed/ants_prop.xlsx"
wb.save(out_path)
print(f"Saved → {out_path}")
print(f"ANTS rows: {len(ants)}")
print(f"Tag distribution:\n{ants['Tag'].value_counts()}")
