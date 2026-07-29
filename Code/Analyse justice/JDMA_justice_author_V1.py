import json
import re

import pandas as pd
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID = "google/gemma-4-26B-A4B-it"
INPUT_PATH = "JDMA_emotions_echantillon_50.csv"
OUTPUT_PATH = "JDMA_justice_author_50_v2.csv"
TEXT_COL = "Description"
MAX_NEW_TOKENS = 96
MAX_CHARS = 8000

# ---------------------------------------------------------------------------
# 2. LES TROIS PROMPTS
# ---------------------------------------------------------------------------
TACHES = [
    {
        "dim": "distributive",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Distributive         
Selon J. Stacy Adams, un sentiment d'injustice distributive arrive lorsque le locuteur estime avoir
reçu moins, ou moins bien, que ce à quoi il a droit, ou que ce que les autres ont
reçu. C'est un jugement d'équité.
    -1 si un sentiment d'injustice distributive est exprimé
     1 si un sentiment de justice distributive est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé
""".strip(),
        "exemples": [
            ("Ma demande a été refusée alors que je remplis toutes les conditions indiquées.", -1),
            ("La démarche a été rapide et simple.", 0),
            ("Les délais d'attente sont trop longs et m'empêchent d'accéder à mes droits.", -1),
            ("Bien reçu, l'aide apportée a été parfaite.", 1),
        ],
    },
    {
        "dim": "procedurale",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Procédurale
Selon Gerald Leventhal, un sentiment d'injustice procédurale arrive lorsque le locuteur estime que les règles n'ont pas été appliquées également.
C'est un jugement de régularité.
    -1 si un sentiment d'injustice procédurale est exprimé
     1 si un sentiment de justice procédurale est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé
     
""".strip(),
        "exemples": [
            ("On a refusé d'examiner les justificatifs que j'avais fournis.", -1),
            ("Ma demande a été refusée, mais les critères annoncés montrent que je n'étais pas éligible.", 1),
            ("Le site a planté, impossible de finaliser.", 0),
        ],
    },
    {
        "dim": "interactionnelle",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Interactionnelle
Selon Robert Bies & Joseph Moag, un sentiment d'injustice interactionnelle arrive lorsque le locuteur estime ne pas avoir été traité avec le respect dû.
C'est un jugement de dignité.
    -1 si un sentiment d'injustice interactionnelle est exprimé
     1 si un sentiment de justice interactionnelle est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé
""".strip(),
        "exemples": [
            ("L'agent m'a écouté avec bienveillance", 1),
            ("Le conseiller a été méprisant.", -1),
            ("La démarche a été rapide.", 0)
        ],
    },
]

VALEURS = (-1, 0, 1)

# ---------------------------------------------------------------------------
# 3. MODÈLE
# ---------------------------------------------------------------------------
print(f"Chargement de {MODEL_ID}…", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="auto",
)
model.eval()

# ---------------------------------------------------------------------------
# 4. PARSING
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(
    r"<think>.*?</think>|<\|channel>thought.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_reply(reply, dim):
    if not reply:
        return None
    reply = _THINK_RE.sub(" ", reply)
    for m in reversed(_JSON_RE.findall(reply)):
        try:
            data = json.loads(m)
        except json.JSONDecodeError:
            continue
        if dim in data:
            try:
                v = int(data[dim])
            except (TypeError, ValueError):
                return None
            return v if v in VALEURS else None
    return None


# ---------------------------------------------------------------------------
# 5. GÉNÉRATION
# ---------------------------------------------------------------------------
@torch.inference_mode()
def noter(tache, text):
    exemples = "\n".join(f"{t} --> {c}" for t, c in tache["exemples"])
    messages = [
        {"role": "system", "content": tache["system"] + "\n\nExemples :\n" + exemples},
        {"role": "user", "content":
            f'Texte à évaluer :\n"""{text}"""\n\n'
            "Réponds exactement dans ce format JSON :\n"
            f'{{"{tache["dim"]}": -1|0|1}}'},
    ]
    kw = dict(tokenize=True, return_dict=True, return_tensors="pt",
              add_generation_prompt=True, enable_thinking=False)
    try:
        inputs = processor.apply_chat_template(messages, **kw)
    except TypeError:
        kw.pop("enable_thinking")
        inputs = processor.apply_chat_template(messages, **kw)
    inputs = inputs.to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    brut = processor.decode(out[0][input_len:], skip_special_tokens=True)
    return parse_reply(brut, tache["dim"])


# ---------------------------------------------------------------------------
# 6. BOUCLE PRINCIPALE
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_PATH)
textes = [("" if pd.isna(t) else str(t))[:MAX_CHARS] for t in df[TEXT_COL]]

for tache in TACHES:
    if not tache["dim"]:
        continue
    print(f"\n--- {tache['dim']} ---", flush=True)
    codes = []
    for i, texte in enumerate(textes, start=1):
        if not texte.strip():
            codes.append(None)
        else:
            try:
                codes.append(noter(tache, texte))
            except Exception as e:
                print(f"ligne {i} : {type(e).__name__}: {e}", flush=True)
                codes.append(None)
        if i % 10 == 0:
            print(f"{i}/{len(textes)}", flush=True)
    df[tache["dim"]] = codes

df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
print(f"\nTerminé -> {OUTPUT_PATH}")
