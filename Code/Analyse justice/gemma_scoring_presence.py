"""
Notation automatique des trois dimensions de la justice organisationnelle
(distributive, procédurale, interactionnelle) pour chaque ligne de la colonne
'Description' d'un DataFrame.

Schéma de mesure — UN score entier par dimension :
    0            : dimension NON évoquée dans le texte.
    -1, +1       : dimension évoquée, VALENCE signée SANS neutre
                     (-1 injuste, +1 juste).
    -> le SIGNE = direction (injuste/juste). On note la PRÉSENCE d'une
       (in)justice, sans intensité.
    Attention analyse : le 0 encode l'ABSENCE, pas un point neutre. Pour une
    moyenne de valence, filtrer les 0 ; pour un taux de présence, compter les != 0.

Modèle : Gemma 4 26B A4B (MoE) — variante instruite (API Gemma 4, thinking OFF).

Prérequis :
    pip install -U transformers torch torchvision accelerate pandas openpyxl pillow
    Lancer avec :  CUDA_VISIBLE_DEVICES=0 python gemma_scoring.py
"""

import json
import re
import pandas as pd
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from string import Template

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID    = "google/gemma-4-26B-A4B-it"
INPUT_PATH  = "JDMA_emotions_echantillon_1000.csv"
TEXT_COL    = "Description"
OUTPUT_PATH = "JDMA_justice_presence1000.csv"



#V1 — présence (-1 / 0 / +1)
# DEFINITIONS =
# """"\
# La justice est le jugement de ce qui est conforme au droit, ce qui est équitable, intègre, vertueux. C’est l’exigence morale de respecter les droits de chacun.
# La justice comporte trois dimensions non-exclusives : la justice distributive, la justice procédurale et la justice interactionnelle.
#
# La justice distributive : jugement du résultat obtenu et de la distribution des ressources. Le résultat est-il proportionnel aux coûts et efforts encourus ? Est-il proportionnel au résultat obtenu par d’autres usagers ou autres catégories d’usagers ?
#
# La justice procédurale : jugement de la procédure en amont du résultat. L’usager est-il libre de partager ses opinions et de participer au processus ? L’opinion de l’usager est-elle prise en compte dans la décision menant au résultat ? Y a-t-il un processus de recours et est-il simple d’accès ? Le recours est-il traité à temps ? Les réponses offertes à l’usagers sont-elles adaptées à la situation ?
#
# La justice interactionnelle : jugement de la transparence de la procédure en amont du résultat et du respect envers l’usager durant la procédure. La décision du résultat est-elle justifiée et expliquée ? L’usager a-t-il reçu des excuses ? Les informations fournies à l’usager étaient-elles vraies ? L’usager a-t-il été traité avec respect et courtoisie ? L’interlocuteur de l’usager a fourni un effort pour résoudre le problème de l’usager ? L’usager a-t-il reçu suffisamment d’attention, de dignité et d’empathie ?
#
# Exemples
# Exemple 1 :
# « Le site a planté trois fois, impossible de finaliser. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 2 :
# « La démarche est longue et il faut fournir trop de documents. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 3 :
# « Ma demande a été refusée, mais les critères annoncés montrent
# que je n'étais pas éligible. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": 1}
#
# Exemple 4 :
# « Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
# Réponse :
# {"distributive": -1, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 5 :
# « Le montant versé est très inférieur au montant auquel j'ai droit. »
# Réponse :
# {"distributive": -1, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 6 :
# « On a refusé d'examiner les justificatifs que j'avais fournis. »
# Réponse :
# {"distributive": 0, "procedurale": -1, "interactionnelle": 0}
#
# Exemple 7 :
# « Mon recours a été examiné et l'erreur a été corrigée. »
# Réponse :
# {"distributive": 0, "procedurale": 1, "interactionnelle": 0}
#
# Exemple 8 :
# « La démarche a été rapide et simple. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 9 :
# « Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
# Réponse :
# {"distributive": 0, "procedurale": -1, "interactionnelle": -1}
#
# Exemple 10 :
# « Le conseiller a été méprisant. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": -1}
#
# Exemple 11 :
# « L'agent m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": 1}
#
# Exemple 12 :
# « On a refusé ma demande sans jamais m'expliquer pourquoi. »
# Réponse :
# {"distributive": 0, "procedurale": 0, "interactionnelle": -1}
#
# Exemple 13 :
# « Le service ne répond jamais au téléphone. »
# Réponse :
# {"distributive": 0, "procedurale": -1, "interactionnelle": 0}

# # V2 + v3 = V2 avec plus d'exemples
# DEFINITIONS = """\
# La justice est le jugement de ce qui est conforme au droit, ce qui est équitable, intègre, vertueux. C’est l’exigence morale de respecter les droits de chacun.
# La justice comporte trois dimensions non-exclusives : la justice distributive, la justice procédurale et la justice interactionnelle.
#
# La justice distributive : jugement du résultat obtenu par rapport à ce qui est dû  et de la distribution des ressources. Le résultat est-il proportionnel au résultat obtenu par d’autres usagers ou autres catégories d’usagers ?
#
# La justice procédurale : jugement de la procédure en amont du résultat. L’usager est-il libre de partager ses opinions et de participer au processus ? L’opinion de l’usager est-elle prise en compte dans la décision menant au résultat ? La réalisation de la procédure entrave-t-elle l'accès par l'usager à ses droits ? Y a-t-il un processus de recours accessible ? Le recours est-il traité à temps ? Les réponses offertes à l’usagers sont-elles adaptées à la situation ?
#
# La justice interactionnelle : jugement de la transparence de la procédure en amont du résultat et du respect envers l’usager durant la procédure. La décision du résultat est-elle justifiée et expliquée ? L’usager a-t-il reçu des excuses ? Les informations fournies à l’usager étaient-elles vraies ? L’usager a-t-il été traité avec respect et courtoisie ? L’interlocuteur de l’usager a fourni un effort pour résoudre le problème de l’usager ? L’usager a-t-il reçu suffisamment d’attention, de dignité et d’empathie ?
#
# Exemples
# Exemple 1 :
# « Le site a planté trois fois, impossible de finaliser. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}
#
# Exemple 2 :
# « La démarche est longue et il faut fournir trop de documents. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}
#
# Exemple 3 :
# « Ma demande a été refusée, mais les critères annoncés montrent
# que je n'étais pas éligible. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 1}
#
# Exemple 4 :
# « Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
# Réponse :
# {""distributive"": -1, ""procedurale"": 0, ""interactionnelle"": 0}
#
# Exemple 5 :
# « Le montant versé est très inférieur au montant auquel j'ai droit. »
# Réponse :
# {""distributive"": -1, ""procedurale"": 0, ""interactionnelle"": 0}
#
# Exemple 6 :
# « On a refusé d'examiner les justificatifs que j'avais fournis. »
# Réponse :
# {""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}
#
# Exemple 7 :
# « Mon recours a été examiné et l'erreur a été corrigée. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 1, ""interactionnelle"": 0}
#
# Exemple 8 :
# « La démarche a été rapide et simple. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}
#
# Exemple 9 :
# « Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
# Réponse :
# {""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": -1}
#
# Exemple 10 :
# « Le conseiller a été méprisant. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": -1}
#
# Exemple 11 :
# « L'agent m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 1}
#
# Exemple 12 :
# « On a refusé ma demande sans jamais m'expliquer pourquoi. »
# Réponse :
# {""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": -1}
#
# Exemple 13 :
# « Le service ne répond jamais au téléphone. »
# Réponse :
# {""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}
#
# Exemple 14:
# « Les délais d'attente sont déraisonablement longs et m'empêchent d'accéder à mes droits. »
# Réponse :
# {""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}
#
# Exemple 15 (UX positive → rien) :
# « Votre site est simple et intuitif, ma démarche s'est très bien déroulée. Bravo. »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 16 (UX positive) :
# « La procédure en ligne était très claire, tout s'est bien passé. »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 17 (suggestion d'amélioration) :
# « Il serait pratique de pouvoir modifier ma date de retour directement en ligne. »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 18 (étonnement / question, sans contestation) :
# « Je suis surprise de devoir déduire moi-même mes cotisations ; pourquoi n'est-ce pas automatique ? »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 19 (gêne légère + suggestion) :
# « Il est un peu compliqué de joindre le service ; il serait utile d'ajouter une prise de rendez-vous en ligne. »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#
# Exemple 20 (délai/coût qui ne bloque pas un droit → pas distributive) :
# « Les délais de versement sont trop longs : je dois avancer les frais et attendre presque un an. »
# {"distributive": 0, "procedurale": 0, "interactionnelle": 0}
#    → contraste avec l'Exemple 14, où le délai EMPÊCHE l'accès à un droit (proc −1).

# V4 avec plus d'exemples
DEFINITIONS = """\
La justice est le jugement de ce qui est conforme au droit, ce qui est équitable, intègre, vertueux. C’est l’exigence morale de respecter les droits de chacun.
La justice comporte trois dimensions non-exclusives : la justice distributive, la justice procédurale et la justice interactionnelle.

La justice distributive : jugement du résultat obtenu par rapport à ce qui est dû  et de la distribution des ressources. Le résultat est-il proportionnel au résultat obtenu par d’autres usagers ou autres catégories d’usagers ?
Un droit refusé ou une inégalité de traitement entre catégories d'usagers relève de la distributive. Les délais, lenteurs et bugs n'en relèvent pas.
Distributive = uniquement le RÉSULTAT / montant / droit obtenu ou REFUSÉ, au regard de ce qui est dû ou de ce qu'obtiennent d'autres usagers. Un droit nié ou une inégalité entre catégories d'usagers = distributive. Les délais et lenteurs n'en font PAS partie.

La justice procédurale : jugement de la procédure en amont du résultat. L’usager est-il libre de partager ses opinions et de participer au processus ? L’opinion de l’usager est-elle prise en compte dans la décision menant au résultat ? La réalisation de la procédure entrave-t-elle l'accès par l'usager à ses droits ? Y a-t-il un processus de recours accessible ? Le recours est-il traité à temps ? Les réponses offertes à l’usagers sont-elles adaptées à la situation ?
La simplicité ou la rapidité perçues, comme les pannes techniques, ne sont pas des jugements procéduraux → 0. L'absence de réponse ou de recours relève bien de la procédurale.
L'absence de réponse, de recours, de rendez-vous ou de traitement = PROCÉDURALE.

La justice interactionnelle : jugement de la transparence de la procédure en amont du résultat et du respect envers l’usager durant la procédure. La décision du résultat est-elle justifiée et expliquée ? L’usager a-t-il reçu des excuses ? Les informations fournies à l’usager étaient-elles vraies ? L’usager a-t-il été traité avec respect et courtoisie ? L’interlocuteur de l’usager a fourni un effort pour résoudre le problème de l’usager ? L’usager a-t-il reçu suffisamment d’attention, de dignité et d’empathie ?
Elle suppose une interaction humaine effective. L'absence totale de réponse ou de contact ne relève PAS de l'interactionnelle mais de la procédurale.
L'interactionnelle exige une interaction humaine effective dont on juge le respect, le ton, la transparence ou l'effort fourni.

Exemples
Exemple 1 :
« Le site a planté trois fois, impossible de finaliser. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}

Exemple 2 :
« La démarche est longue et il faut fournir trop de documents. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}

Exemple 3 :
« Ma demande a été refusée, mais les critères annoncés montrent
que je n'étais pas éligible. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 1}

Exemple 4 :
« Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
Réponse :
{""distributive"": -1, ""procedurale"": 0, ""interactionnelle"": 0}

Exemple 5 :
« Le montant versé est très inférieur au montant auquel j'ai droit. »
Réponse :
{""distributive"": -1, ""procedurale"": 0, ""interactionnelle"": 0}

Exemple 6 :
« On a refusé d'examiner les justificatifs que j'avais fournis. »
Réponse :
{""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}

Exemple 7 :
« Mon recours a été examiné et l'erreur a été corrigée. »
Réponse :
{""distributive"": 0, ""procedurale"": 1, ""interactionnelle"": 0}

Exemple 8 :
« La démarche a été rapide et simple. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 0}

Exemple 9 :
« Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
Réponse :
{""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": -1}

Exemple 10 :
« Le conseiller a été méprisant. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": -1}

Exemple 11 :
« L'agent m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": 1}

Exemple 12 :
« On a refusé ma demande sans jamais m'expliquer pourquoi. »
Réponse :
{""distributive"": 0, ""procedurale"": 0, ""interactionnelle"": -1}

Exemple 13 :
« Le service ne répond jamais au téléphone. »
Réponse :
{""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}

Exemple 14:
« Les délais d'attente sont déraisonablement longs et m'empêchent d'accéder à mes droits. »
Réponse :
{""distributive"": 0, ""procedurale"": -1, ""interactionnelle"": 0}

Exemple 15 (UX positive → rien) :
« Votre site est simple et intuitif, ma démarche s'est très bien déroulée. Bravo. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 16 (UX positive) :
« La procédure en ligne était très claire, tout s'est bien passé. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 17 (suggestion d'amélioration) :
« Il serait pratique de pouvoir modifier ma date de retour directement en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 18 (étonnement / question, sans contestation) :
« Je suis surprise de devoir déduire moi-même mes cotisations ; pourquoi n'est-ce pas automatique ? »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 19 (gêne légère + suggestion) :
« Il est un peu compliqué de joindre le service ; il serait utile d'ajouter une prise de rendez-vous en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 20 (délai/coût qui ne bloque pas un droit → pas distributive) :
« Les délais de versement sont trop longs : je dois avancer les frais et attendre presque un an. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
   → contraste avec l'Exemple 14, où le délai EMPÊCHE l'accès à un droit (proc −1).


TEXTE À ÉVALUER
\"\"\"$texte\"\"\"
Réponds exactement dans ce format JSON :
{"distributive": <score>, "procedurale": <score>, "interactionnelle": <score>}
""".strip()

# ---------------------------------------------------------------------------
# 2. CHARGEMENT DU MODÈLE SUR GPU  (API Gemma 4)
# ---------------------------------------------------------------------------
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()

# ---------------------------------------------------------------------------
# 3. CONSTRUCTION DU PROMPT
# ---------------------------------------------------------------------------
DIMS = ["distributive", "procedurale", "interactionnelle"]

def build_messages(text: str):
    #V7
    system = """
    Tu dois coder la justice organisationnelle perçue dans une réclamation d'usager.
    Pour chacune des trois dimensions — distributive, procédurale et interactionnelle —
    attribue exactement un score entier parmi :
    - 0 : la dimension de justice n'est pas évoquée ou ne peut pas être établie
      à partir du texte ;
    - -1 : la dimension est évoquée et jugée injuste ;
    - +1 : la dimension est évoquée et jugée juste.
    Le score 0 signifie uniquement « dimension non établie ». Il ne signifie pas « expérience neutre ».
    Ne déduis pas une injustice uniquement parce que l'expérience est négative. 
    Difficulté technique/informatique (site qui plante, page blanche, message d'erreur, bug, lenteur du site, déconnexions) n'est pas lié à la justice
    Simplicité, clarté, rapidité ou ergonomie d'un service (« simple », « intuitif », « pratique », « bien déroulé », « formalités simples ») = confort d'usage, PAS une justice.
    Réponds uniquement par un objet JSON valide, sans commentaire, sans justification et sans texte supplémentaire.
    """.strip()
    user = f"""Définitions :
{DEFINITIONS}

Texte à évaluer :
\"\"\"{text}\"\"\"

Réponds exactement dans ce format JSON (chaque score = 0 si non mentionnée, sinon -1 ou +1) :
{{"distributive": <score>, "procedurale": <score>, "interactionnelle": <score>}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

# ---------------------------------------------------------------------------
# 4. GÉNÉRATION + PARSING ROBUSTE
# ---------------------------------------------------------------------------
def _empty():
    return {d: None for d in DIMS}

def _clip(v):
    try:
        return max(-1, min(1, int(v)))
    except (TypeError, ValueError):
        return None

@torch.inference_mode()
def score_text(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return _empty()

    inputs = processor.apply_chat_template(
        build_messages(text),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    reply = processor.decode(out[0][input_len:], skip_special_tokens=True)

    m = re.search(r"\{.*\}", reply, re.DOTALL)
    if not m:
        return _empty()
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return _empty()

    return {d: _clip(data.get(d)) for d in DIMS}

# ---------------------------------------------------------------------------
# 5. BOUCLE PRINCIPALE
# ---------------------------------------------------------------------------
df = pd.read_excel(INPUT_PATH) if INPUT_PATH.endswith((".xlsx", ".xls")) else pd.read_csv(INPUT_PATH)

results = []
for i, txt in enumerate(df[TEXT_COL].tolist()):
    results.append(score_text(txt))
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(df)} lignes traitées")

scores = pd.DataFrame(results, index=df.index)
df = pd.concat([df, scores], axis=1)

df.to_excel(OUTPUT_PATH, index=False) if OUTPUT_PATH.endswith((".xlsx", ".xls")) else df.to_csv(OUTPUT_PATH, index=False)
print(f"Terminé → {OUTPUT_PATH}")
