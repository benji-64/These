"""
justice_court.py — notation de l'échantillon de 50 par Gemma, avec mesure
de l'incertitude du modèle.

Fait tourner google/gemma-4-26B-A4B-it avec le prompt V5 importé de
prompt_justice2.py (source unique de vérité) sur JDMA_emotions_echantillon_50.csv.

Volontairement minimal : pas de sharding, pas de reprise, pas de checkpoint.
Pour les gros volumes, utiliser justice_multimodel_scoring.py.

Schéma de notation (cf. prompt_justice2) :
    justice                            : -1 | 0 | +1
    resultat / procedure / interaction :  0 | 1
Une cellule vide (NaN) = réponse du modèle non parsable ou hors barème.

MESURE DE L'INCERTITUDE
-----------------------
Le décodage reste glouton (do_sample=False) : la sortie est donc réplicable.
Mais on récupère en plus, à la position du token qui porte la valeur de chaque
dimension, la distribution de probabilité complète du modèle. On la restreint
aux modalités du barème, on la renormalise, et on en tire :

    p_<dim>      probabilité de la modalité EFFECTIVEMENT retenue (0 à 1).
                 0.95 = le modèle est catégorique ; 0.51 = pile ou face.
    masse_<dim>  probabilité totale placée sur les modalités licites AVANT
                 renormalisation. Une masse faible (< 0.9) signale que le
                 modèle partait écrire autre chose qu'un score : p_<dim> est
                 alors une confiance en trompe-l'oeil, à traiter avec méfiance.
    p_justice_m1 / p_justice_0 / p_justice_p1
                 distribution complète sur la variable centrale.

Ces colonnes ne changent PAS la notation : elles la qualifient. Usage typique :
refaire les analyses sur le sous-ensemble p_justice >= 0.80 et vérifier que les
conclusions tiennent ; ou faire coder à la main en priorité les lignes où le
modèle hésite.

Prérequis :
    pip install -U transformers torch accelerate pandas
Lancer :
    CUDA_VISIBLE_DEVICES=0 python justice_court.py
"""

import json
import re

import pandas as pd
import torch
import torch.nn.functional as F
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

from prompt_justice2 import BAREME, DIMS, SIGNATURE, build_messages, valider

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
TOPK           = 50      # nb de tokens inspectés pour reconstruire la distribution
SEUIL_CONF     = 0.80    # seuil de confiance utilisé dans le résumé final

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
    """Extrait les 4 scores d'une réponse potentiellement bruitée."""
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
# 4. INCERTITUDE : distribution du modèle sur le barème
# ---------------------------------------------------------------------------
def _modalite(tok_str):
    """À quelle modalité correspond ce token candidat ? (-1, 0, 1 ou None)"""
    s = tok_str.strip()
    if s.startswith("-"):
        return -1
    if s.startswith("0"):
        return 0
    if s.startswith("1"):
        return 1
    return None


def distributions(gen_ids, scores):
    """Pour chaque dimension, la proba brute (non renormalisée) de chaque modalité.

    Méthode : on décode la sortie token par token pour connaître la position en
    caractères de chaque token, on repère le premier token de la valeur qui suit
    "<dim>": , puis on lit la distribution du modèle À CETTE ÉTAPE de génération.
    Le regroupement se fait sur le texte décodé des tokens candidats, ce qui rend
    la mesure indépendante du tokenizer.
    """
    pieces = [processor.decode([int(i)], skip_special_tokens=True) for i in gen_ids]
    texte, debuts, pos = "".join(pieces), [], 0
    for p in pieces:
        debuts.append(pos)
        pos += len(p)
    fins = debuts[1:] + [pos]

    out = {d: None for d in DIMS}
    if len(scores) != len(pieces):
        return out
    for dim in DIMS:
        occ = list(re.finditer(rf'"{dim}"\s*:\s*', texte))
        if not occ:
            continue
        off = occ[-1].end()                       # 1er caractère de la valeur
        t = next((k for k in range(len(pieces)) if debuts[k] <= off < fins[k]), None)
        if t is None:
            continue
        probs = F.softmax(scores[t][0].float(), dim=-1)
        top = torch.topk(probs, min(TOPK, probs.numel()))
        dist = {v: 0.0 for v in BAREME[dim]}
        for p, idx in zip(top.values.tolist(), top.indices.tolist()):
            m = _modalite(processor.decode([idx], skip_special_tokens=True))
            if m in dist:
                dist[m] += p
        out[dim] = dist
    return out


def colonnes_incertitude(dists, scores_parses):
    """Aplatit les distributions en colonnes de sortie."""
    col = {}
    for dim in DIMS:
        d, s = dists.get(dim), scores_parses.get(dim)
        masse = sum(d.values()) if d else 0.0
        col[f"masse_{dim}"] = round(masse, 4) if d else None
        if d and masse > 0:
            norm = {k: v / masse for k, v in d.items()}
            # probabilité de la modalité retenue ; à défaut, de la modalité modale
            col[f"p_{dim}"] = round(norm[s] if s in norm else max(norm.values()), 4)
            if dim == "justice":
                col["p_justice_m1"] = round(norm[-1], 4)
                col["p_justice_0"]  = round(norm[0], 4)
                col["p_justice_p1"] = round(norm[1], 4)
        else:
            col[f"p_{dim}"] = None
            if dim == "justice":
                col["p_justice_m1"] = col["p_justice_0"] = col["p_justice_p1"] = None
    return col


# ---------------------------------------------------------------------------
# 5. GÉNÉRATION
# ---------------------------------------------------------------------------
@torch.inference_mode()
def noter(text: str):
    """Renvoie (texte brut, scores, colonnes d'incertitude)."""
    kw = dict(tokenize=True, return_dict=True, return_tensors="pt",
              add_generation_prompt=True, enable_thinking=False)
    try:
        inputs = processor.apply_chat_template(build_messages(text), **kw)
    except TypeError:                          # template sans le kwarg enable_thinking
        kw.pop("enable_thinking")
        inputs = processor.apply_chat_template(build_messages(text), **kw)
    inputs = inputs.to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    out = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        return_dict_in_generate=True, output_scores=True,   # <- logits par étape
    )
    gen_ids = out.sequences[0][input_len:]
    brut = processor.decode(gen_ids, skip_special_tokens=True)
    sc = parse_reply(brut)
    return brut, sc, colonnes_incertitude(distributions(gen_ids, out.scores), sc)


# ---------------------------------------------------------------------------
# 6. BOUCLE PRINCIPALE
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_PATH)
print(f"{len(df)} lignes à noter.", flush=True)

VIDE = {d: None for d in DIMS}
lignes = []
for i, texte in enumerate(df[TEXT_COL].tolist(), start=1):
    texte = ("" if pd.isna(texte) else str(texte))[:MAX_CHARS]
    if not texte.strip():
        brut, sc, inc = "", dict(VIDE), colonnes_incertitude({}, VIDE)
    else:
        try:
            brut, sc, inc = noter(texte)
        except Exception as e:
            brut = f"__ERREUR__ {type(e).__name__}: {e}"
            sc, inc = dict(VIDE), colonnes_incertitude({}, VIDE)
    lignes.append({**sc, **inc, "prompt": SIGNATURE, "raw": brut[:300]})
    if i % 10 == 0:
        print(f"{i}/{len(df)}", flush=True)

res = pd.concat([df.reset_index(drop=True), pd.DataFrame(lignes)], axis=1)
res.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 7. CONTRÔLE RAPIDE
# ---------------------------------------------------------------------------
print(f"\nTerminé -> {OUTPUT_PATH}")
print(f"Réponses non parsables : {int(res[DIMS].isna().all(axis=1).sum())}/{len(res)}\n")
print(f"{'dimension':13s} {'NaN':>4s} {'p médian':>9s} {'p<seuil':>8s} {'masse méd.':>11s}  distribution")
for d in DIMS:
    p, m = res[f"p_{d}"], res[f"masse_{d}"]
    print(f"{d:13s} {int(res[d].isna().sum()):4d} "
          f"{p.median():9.3f} {int((p < SEUIL_CONF).sum()):8d} {m.median():11.3f}  "
          f"{res[d].value_counts(dropna=True).sort_index().to_dict()}")
print(f"\n(p<seuil = nb de lignes où la confiance est < {SEUIL_CONF} : à recoder à la main en priorité)")
