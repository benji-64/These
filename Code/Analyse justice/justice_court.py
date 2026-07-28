"""
justice_court.py — notation de l'échantillon de 50 par Gemma.

Fait tourner google/gemma-4-26B-A4B-it avec le prompt importé de
prompt_justice2.py (source unique de vérité) sur JDMA_emotions_echantillon_50.csv.

Volontairement minimal : pas de sharding, pas de reprise, pas de checkpoint.
Pour les gros volumes, utiliser justice_multimodel_scoring.py.

Schéma de notation : voir BAREME dans prompt_justice2.py. Le script n'en
redéfinit rien, il l'importe — l'échelle demandée au modèle et l'échelle
acceptée au parsing ne peuvent donc pas diverger.
Une cellule vide (NaN) = réponse du modèle non parsable ou hors barème.

Décodage glouton (do_sample=False) : la sortie est réplicable d'un run à l'autre.
La colonne `prompt` porte la signature du prompt utilisé, ce qui permet de savoir
après coup quelle version a produit quels scores.

Prérequis :
    pip install -U transformers torch accelerate pandas
Lancer :
    CUDA_VISIBLE_DEVICES=0 python justice_court.py
"""

import json
import re

import pandas as pd
import torch
try:
    from transformers import AutoProcessor, AutoModelForMultimodalLM
except ImportError as e:                       # transformers anterieur a Gemma 4
    import transformers
    raise SystemExit(
        f"transformers {transformers.__version__} ne connait pas AutoModelForMultimodalLM.\n"
        "Gemma 4 exige une version recente. Dans l'environnement conda 'gemma' :\n"
        "    pip install -U transformers accelerate\n"
        f"(erreur d'origine : {e})"
    )

from prompt_justice2 import DIMS, SIGNATURE, build_messages, valider

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID       = "google/gemma-4-26B-A4B-it"
INPUT_PATH     = "JDMA_emotions_echantillon_50.csv"
OUTPUT_PATH    = f"JDMA_justice_court_50_{SIGNATURE}.csv"  # versionné : un run
                                                          # n'écrase jamais le précédent
TEXT_COL       = "Description"
ID_COL         = "ID expérience"
MAX_NEW_TOKENS = 96      # JSON d'une ligne + marge pour le bloc thought vide de Gemma 4
MAX_CHARS      = 8000    # tronque les descriptions extrêmes

# Le barème (BAREME) et le validateur (valider) viennent de prompt_justice2 :
# l'échelle n'est définie qu'à un seul endroit du projet.

# ---------------------------------------------------------------------------
# 2. MODÈLE
# ---------------------------------------------------------------------------
print(f"Prompt      : {SIGNATURE}", flush=True)
print(f"Chargement de {MODEL_ID}…", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="auto",
)
model.eval()

# ---------------------------------------------------------------------------
# 3. PARSING DES SCORES
# ---------------------------------------------------------------------------
# Deux formats de raisonnement possibles : <think>…</think> (Qwen, Nemotron)
# et <|channel>thought…<channel|> (Gemma 4, emis meme avec thinking desactive).
_THINK_RE = re.compile(
    r"<think>.*?</think>|<\|channel>thought.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_JSON_RE  = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_reply(reply: str) -> dict:
    """Extrait les scores d'une réponse potentiellement bruitée."""
    if not reply:
        return {d: None for d in DIMS}
    reply = _THINK_RE.sub(" ", reply)                # retire un éventuel raisonnement
    for m in reversed(_JSON_RE.findall(reply)):      # le dernier JSON est le plus fiable
        try:
            data = json.loads(m)
        except json.JSONDecodeError:
            continue
        if any(d in data for d in DIMS):
            return {d: valider(d, data.get(d)) for d in DIMS}
    return {d: None for d in DIMS}


# ---------------------------------------------------------------------------
# 4. GÉNÉRATION
# ---------------------------------------------------------------------------
@torch.inference_mode()
def noter(text: str):
    """Renvoie (texte brut de la réponse, scores parsés)."""
    kw = dict(tokenize=True, return_dict=True, return_tensors="pt",
              add_generation_prompt=True, enable_thinking=False)
    try:
        inputs = processor.apply_chat_template(build_messages(text), **kw)
    except TypeError:                          # template sans le kwarg enable_thinking
        kw.pop("enable_thinking")
        inputs = processor.apply_chat_template(build_messages(text), **kw)
    inputs = inputs.to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    brut = processor.decode(out[0][input_len:], skip_special_tokens=True)
    return brut, parse_reply(brut)


# ---------------------------------------------------------------------------
# 5. BOUCLE PRINCIPALE
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_PATH)
print(f"{len(df)} lignes à noter.", flush=True)

VIDE = {d: None for d in DIMS}
lignes = []
for i, texte in enumerate(df[TEXT_COL].tolist(), start=1):
    texte = ("" if pd.isna(texte) else str(texte))[:MAX_CHARS]
    if not texte.strip():
        brut, sc = "", dict(VIDE)
    else:
        try:
            brut, sc = noter(texte)
        except Exception as e:
            brut, sc = f"__ERREUR__ {type(e).__name__}: {e}", dict(VIDE)
    lignes.append({**sc, "prompt": SIGNATURE, "raw": brut[:300]})
    if i % 10 == 0:
        print(f"{i}/{len(df)}", flush=True)

res = pd.concat([df.reset_index(drop=True), pd.DataFrame(lignes)], axis=1)
res.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 6. CONTRÔLE RAPIDE
# ---------------------------------------------------------------------------
print(f"\nTerminé -> {OUTPUT_PATH}")
print(f"Réponses non parsables : {int(res[DIMS].isna().all(axis=1).sum())}/{len(res)}\n")
print(f"{'dimension':13s} {'NaN':>4s}  distribution")
for d in DIMS:
    print(f"{d:13s} {int(res[d].isna().sum()):4d}  "
          f"{res[d].value_counts(dropna=True).sort_index().to_dict()}")
