"""
Notation automatique des trois dimensions de la justice organisationnelle
(distributive, procédurale, interactionnelle) pour chaque ligne de la colonne
'Description' d'un DataFrame.

Schéma de mesure — UN score entier par dimension :
    0            : dimension NON évoquée dans le texte.
    -2, -1, +1, +2 : dimension évoquée, VALENCE signée SANS neutre
                     (-2 très injuste, -1 plutôt injuste, +1 plutôt juste, +2 très juste).
    -> le SIGNE = direction (injuste/juste), |valeur| = intensité.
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

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID    = "google/gemma-4-26B-A4B-it"
INPUT_PATH  = "JDMA_emotions_echantillon_500.csv"
TEXT_COL    = "Description"
OUTPUT_PATH = "JDMA_justice_noteev5.3.csv"

# DEFINITIONS = """\
# - distributive : équité des RÉSULTATS / de la répartition (récompenses, sanctions, ressources, délais, charge, ce qui est obtenu ou refusé).
# - procedurale  : équité des PROCÉDURES de décision (cohérence, neutralité, possibilité de s'exprimer, correction des erreurs, transparence du processus).
# - interactionnelle : qualité du TRAITEMENT INTERPERSONNEL (respect, dignité, honnêteté, écoute, explications fournies).
# """

#V5
# DEFINITIONS = """\
# - distributive : justice du RÉSULTAT obtenu une fois la décision prise. Porte sur le FOND et ses conséquences concrètes : montant accordé/refusé, remboursement, sanction, droit ouvert ou fermé, avantage/charge réparti, délai subi comme préjudice. NE PAS coder ici la manière de décider (→ procedurale) ni la façon dont on m'a parlé (→ interactionnelle).
# - procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
# - interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service.  Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.
#
# Règles de départage si plusieurs dimensions semblent s'appliquer :
# - le FOND de ce qui est accordé/refusé → distributive ;
# - la FAÇON de décider (règles, cohérence, recours) → procedurale ;
# - le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
# Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
# """

#V5 exemple
# DEFINITIONS = """\
# - distributive : justice du RÉSULTAT obtenu une fois la décision prise. Question test : « ce que j'ai obtenu (ou qu'on m'a refusé) est-il équitable ? ». Porte sur le FOND et ses conséquences concrètes : montant accordé/refusé, remboursement, sanction, droit ouvert ou fermé, avantage/charge réparti. NE PAS coder ici la manière de décider (→ procedurale) ni la façon dont on m'a parlé (→ interactionnelle).
# - procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Question test : « la décision a-t-elle été prise selon des règles justes ? ». Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
# - interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service. Question test : « ai-je été traité avec respect et correctement informé sur MA situation ? ». Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.
#
# Règles de départage si plusieurs dimensions semblent s'appliquer :
# - le FOND de ce qui est accordé/refusé → distributive ;
# - la FAÇON de décider (règles, cohérence, recours) → procedurale ;
# - le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
# Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
# """

#V5.2
# DEFINITIONS = """\
# - distributive : justice du RÉSULTAT obtenu une fois la décision prise. Porte uniquement sur le montant ou le droit lui-même : trop peu, refusé, supprimé, minoré, mal réparti. Question test : « le montant / le droit lui-même est-il contesté ? » — si je ne conteste que le moment ou le délai de ce que je reçois, ce n'est pas distributif. Recevoir une prestation en retard mais bien l'obtenir → procedurale, pas distributive. NE PAS coder ici la manière de décider…
# - procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Question test : « la décision a-t-elle été prise selon des règles justes ? ». Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
# - interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service. Question test : « ai-je été traité avec respect et correctement informé sur MA situation ? ». Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.
#
# Règles de départage si plusieurs dimensions semblent s'appliquer :
# - le FOND de ce qui est accordé/refusé → distributive ;
# - la FAÇON de décider (règles, cohérence, recours) → procedurale ;
# - le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
# Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
# """

#V5.3
# DEFINITIONS = """\
# - distributive : justice du RÉSULTAT obtenu une fois la décision prise. Porte uniquement sur le montant ou le droit lui-même : trop peu, refusé, supprimé, minoré, mal réparti. Question test : « le montant / le droit lui-même est-il contesté ? » — si je ne conteste que le moment ou le délai de ce que je reçois, ce n'est pas distributif. Recevoir une prestation en retard mais bien l'obtenir → procedurale, pas distributive. NE PAS coder ici la manière de décider…
# - procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Question test : « la décision a-t-elle été prise selon des règles justes ? ». Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
# - interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service. Question test : « ai-je été traité avec respect et correctement informé sur MA situation ? ». Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.
#
# Règles de départage si plusieurs dimensions semblent s'appliquer :
# - le FOND de ce qui est accordé/refusé → distributive ;
# - la FAÇON de décider (règles, cohérence, recours) → procedurale ;
# - le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
# - un service injoignable, lent ou en panne, sans agent ni demande précise en cause → procedurale, jamais interactionnelle.
# Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
# """


#V5.4
DEFINITIONS = """\
- justice = jugement de ce qui est DÛ / ÉQUITABLE selon une norme (mérité, impartial, honnête). À NE PAS confondre avec la QUALITÉ DE SERVICE, qui juge la PERFORMANCE/EXCELLENCE face aux attentes (bon, rapide, compétent, fiable). Règle d'or : si l'énoncé parle d'équité/de dû → justice ; s'il parle de performance/efficacité → qualité de service (étiquette « hors justice »)
- distributive : justice du RÉSULTAT obtenu une fois la décision prise. Porte uniquement sur le montant ou le droit lui-même : trop peu, refusé, supprimé, minoré, mal réparti. Question test : « le montant / le droit lui-même est-il contesté ? » — si je ne conteste que le moment ou le délai de ce que je reçois, ce n'est pas distributif. Recevoir une prestation en retard mais bien l'obtenir → procedurale, pas distributive. NE PAS coder ici la manière de décider (→ procedurale) ni la façon dont on m'a parlé (→ interactionnelle).
- procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Question test : « la décision a-t-elle été prise selon des règles justes ? ». Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
- interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service. Question test : « ai-je été traité avec respect et correctement informé sur MA situation ? ». Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.

Exemples de la frontière :
- « Le site a planté trois fois, impossible de finaliser » → hors justice (qualité).
- « On m'a refusé sans jamais m'expliquer pourquoi » → interactionnelle et distributive.
- « Le conseiller a été méprisant » → interactionnelle (interpersonnel).
- « Dossier traité différemment de celui de mon voisin » → procedurale.
- « Montant accordé bien inférieur à mon droit » → distributive.


Règles de départage si plusieurs dimensions semblent s'appliquer :
- le FOND de ce qui est accordé/refusé → distributive ;
- la FAÇON de décider (règles, cohérence, recours) → procedurale ;
- le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
- une défaillance purement technique ou de performance (site qui plante, lenteur, service injoignable) SANS norme d'équité invoquée → hors justice (0 partout). Elle ne devient PROCÉDURALE que si le texte invoque une norme de procédure : aucune réponse malgré plusieurs relances, aucun recours possible, incohérence de traitement d'un usager à l'autre, erreur non corrigée.
Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
"""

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
    # V3
    # system = (
    #     "Tu es un chercheur en comportement organisationnel qui annote des "
    #     "réclamations d'usagers envers l'administration. Pour CHAQUE dimension "
    #     "de la justice, attribue UN seul score entier : "
    #     "0 si la dimension n'est PAS évoquée dans le texte ; "
    #     "sinon une VALENCE signée, SANS neutre : -2 très injuste, -1 plutôt "
    #     "injuste, +1 plutôt juste, +2 très juste. "
    #     "N'utilise JAMAIS 0 pour une dimension évoquée : si elle est évoquée, "
    #     "choisis obligatoirement une direction (injuste ou juste). "
    #     "Réponds UNIQUEMENT par un objet JSON valide, sans aucun commentaire."
    # )

    # V4
    system = (
        "Pour CHAQUE dimension de la justice, attribue UN seul score entier : "
        "0 si la dimension n'est PAS évoquée dans le texte ; "
        "sinon une VALENCE signée, SANS neutre : -2 très injuste, -1 plutôt "
        "injuste, +1 plutôt juste, +2 très juste. "
        "N'utilise JAMAIS 0 pour une dimension évoquée : si elle est évoquée, "
        "choisis obligatoirement une direction (injuste ou juste). "
        "Réponds UNIQUEMENT par un objet JSON valide, sans aucun commentaire."
    )

    #V6
    # system = (
    #     "Pour CHAQUE dimension de la justice, attribue UN seul score entier : "
    #     "0 si la dimension n'est PAS évoquée dans le texte ; "
    #     "sinon une VALENCE signée, SANS neutre : -3 très injuste, -2 injuste, -1 plutôt "
    #     "injuste, +1 plutôt juste, +2 juste, +3 très juste. "
    #     "N'utilise JAMAIS 0 pour une dimension évoquée : si elle est évoquée, "
    #     "choisis obligatoirement une direction (injuste ou juste). "
    #     "Réponds UNIQUEMENT par un objet JSON valide, sans aucun commentaire."
    # )
    user = f"""Définitions :
{DEFINITIONS}

Texte à évaluer :
\"\"\"{text}\"\"\"

Réponds exactement dans ce format JSON (chaque score = 0 si non mentionnée, sinon -2, -1, +1 ou +2) :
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
        return max(-2, min(2, int(v)))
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
