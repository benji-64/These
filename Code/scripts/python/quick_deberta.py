import torch
import pandas as pd
import os
import math
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

print("begin")

# ─────────────────────────────────────────
# 1. Chargement et filtrage des données
# ─────────────────────────────────────────
print("donnees")
ditp = pd.read_csv('data/raw/2026_05_08_DITP.csv', encoding="utf8", sep=";", low_memory=False)

# Filtre sur la date de publication
ditp["Date de publication"] = pd.to_datetime(
    ditp["Date de publication"], dayfirst=False, errors="coerce"
)
ditp = ditp[ditp["Date de publication"] >= pd.Timestamp("2025-10-21")].copy()

df = ditp[["ID expérience", "Description"]].copy()

# Correction orthographique "amande" → "amende"
mask = df["Description"].str.contains("amande", case=False, na=False)
df.loc[mask, "Description"] = df.loc[mask, "Description"].str.replace(
    "amande", "amende", case=False, regex=True
)



# ─────────────────────────────────────────
# 2. Paramétrage device
# ─────────────────────────────────────────
print("parametrages")

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
    print("GPU not found, running on CPU.")

# ─────────────────────────────────────────
# 3. Classes et paramètres
# ─────────────────────────────────────────
classes = [
    "Angoisse", "Anxiété", "Bonheur", "Colère", "Déception", "Dégoût",
    "Dépit", "Enthousiasme", "Gratitude", "Indignation", "Inquiétude",
    "Plaisir", "Regret", "Réjouissance", "Tranquillité", "Sentiment d'injustice",
]

# pipeline batch_size: controls how many texts the model sees per forward pass
# raise to 4 on GPU/MPS, keep at 8 on CPU
pipeline_batch_size = 8 if device.type in ("cuda", "mps") else 4

# chunk_size: how many rows to accumulate before writing to disk
chunk_size = 1000

output_folder = os.path.join(os.getcwd(), "data/processed")
os.makedirs(output_folder, exist_ok=True)

m = "deberta_2026_05"
hypothesis_template = "The emotions of this text are {}"
csv_file = os.path.join(output_folder, f"{m}.csv")
excel_file = os.path.join(output_folder, f"{m}.xlsx")

zeroshot_classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
    device=device,
    batch_size=pipeline_batch_size,
    multilabel=True,
)

# ─────────────────────────────────────────
# 4. Inférence — batched pipeline input
# ─────────────────────────────────────────
total_rows = len(df)
num_chunks = math.ceil(total_rows / chunk_size)
all_results = []

print(f"Total rows to process: {total_rows} | chunks: {num_chunks} | pipeline batch size: {pipeline_batch_size}")

for chunk_idx in range(num_chunks):
    start = chunk_idx * chunk_size
    end = min(start + chunk_size, total_rows)
    chunk = df.iloc[start:end]

    print(f"Processing chunk {chunk_idx + 1}/{num_chunks} (rows {start}–{end})...")

    texts = chunk["Description"].tolist()
    rows = list(chunk.iterrows())
    num_batches_in_chunk = math.ceil(len(texts) / pipeline_batch_size)

    for batch_idx in range(num_batches_in_chunk):
        b_start = batch_idx * pipeline_batch_size
        b_end = min(b_start + pipeline_batch_size, len(texts))

        batch_texts = texts[b_start:b_end]
        batch_rows = rows[b_start:b_end]

        outputs = zeroshot_classifier(
            batch_texts,
            classes,
            hypothesis_template=hypothesis_template,
            multi_label=True,
        )

        for (idx, row_tuple), output in zip(batch_rows, outputs):
            scores_dict = dict(zip(output["labels"], output["scores"]))
            row_result = {label: scores_dict.get(label, 0.0) for label in classes}
            row_result["ID expérience"] = row_tuple["ID expérience"]
            row_result["Description"] = row_tuple["Description"]
            all_results.append(row_result)

        print(f"  {len(all_results)}/{total_rows} rows processed")

    print(f"  Chunk {chunk_idx + 1} done.")

    if (chunk_idx + 1) % 5 == 0:
        pd.DataFrame(all_results).to_csv(csv_file, index=False, encoding="utf-8-sig")
        print(f"  Checkpoint saved at chunk {chunk_idx + 1}")

# ─────────────────────────────────────────
# 5. Sauvegarde — write once
# ─────────────────────────────────────────
print("Saving results...")

df_final = pd.DataFrame(all_results)[["ID expérience", "Description"] + classes]

# Primary output: CSV (fast, crash-safe, versionable)
df_final.to_csv(csv_file, index=False, encoding="utf-8-sig")
print(f"CSV saved: {csv_file}")

# Secondary output: Excel
df_final.to_excel(excel_file, index=False, engine="openpyxl")
print(f"Excel saved: {excel_file}")

print("Done.")