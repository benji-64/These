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
from string import Template

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID    = "google/gemma-4-26B-A4B-it"
INPUT_PATH  = "JDMA_emotions_echantillon_500.csv"
TEXT_COL    = "Description"
OUTPUT_PATH = "JDMA_justice_noteev7.csv"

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
# DEFINITIONS = """\
# - justice = jugement de ce qui est DÛ / ÉQUITABLE selon une norme (mérité, impartial, honnête). À NE PAS confondre avec la QUALITÉ DE SERVICE, qui juge la PERFORMANCE/EXCELLENCE face aux attentes (bon, rapide, compétent, fiable). Règle d'or : si l'énoncé parle d'équité/de dû → justice ; s'il parle de performance/efficacité → qualité de service (étiquette « hors justice »)
# - distributive : justice du RÉSULTAT obtenu une fois la décision prise. Porte uniquement sur le montant ou le droit lui-même : trop peu, refusé, supprimé, minoré, mal réparti. Question test : « le montant / le droit lui-même est-il contesté ? » — si je ne conteste que le moment ou le délai de ce que je reçois, ce n'est pas distributif. Recevoir une prestation en retard mais bien l'obtenir → procedurale, pas distributive. NE PAS coder ici la manière de décider (→ procedurale) ni la façon dont on m'a parlé (→ interactionnelle).
# - procedurale : justice du PROCESSUS de décision, indépendamment du résultat. Question test : « la décision a-t-elle été prise selon des règles justes ? ». Porte sur : cohérence des règles d'un usager à l'autre, impartialité/neutralité, possibilité de s'exprimer ou de contester, existence d'un recours, correction des erreurs, clarté et prévisibilité des étapes et des critères. Un processus peut être juste même si le résultat déplaît. NE PAS coder ici le contenu du résultat (→ distributive) ni le comportement d'un agent (→ interactionnelle).
# - interactionnelle : justice du TRAITEMENT reçu dans la relation avec l'agent ou le service. Question test : « ai-je été traité avec respect et correctement informé sur MA situation ? ». Deux facettes : (a) interpersonnelle — respect, politesse, dignité, absence de mépris ; (b) informationnelle — explications et justifications adressées à la personne (pourquoi cette décision, quoi faire ensuite), honnêteté de la communication. NE PAS coder ici la transparence générale des règles (→ procedurale) : il s'agit du contact concret, pas de l'architecture du dispositif.
#
# Exemples de la frontière :
# - « Le site a planté trois fois, impossible de finaliser » → hors justice (qualité).
# - « On m'a refusé sans jamais m'expliquer pourquoi » → interactionnelle et distributive.
# - « Le conseiller a été méprisant » → interactionnelle (interpersonnel).
# - « Dossier traité différemment de celui de mon voisin » → procedurale.
# - « Montant accordé bien inférieur à mon droit » → distributive.
#
#
# Règles de départage si plusieurs dimensions semblent s'appliquer :
# - le FOND de ce qui est accordé/refusé → distributive ;
# - la FAÇON de décider (règles, cohérence, recours) → procedurale ;
# - le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
# - une défaillance purement technique ou de performance (site qui plante, lenteur, service injoignable) SANS norme d'équité invoquée → hors justice (0 partout). Elle ne devient PROCÉDURALE que si le texte invoque une norme de procédure : aucune réponse malgré plusieurs relances, aucun recours possible, incohérence de traitement d'un usager à l'autre, erreur non corrigée.
# Un même texte peut activer plusieurs dimensions : les noter séparément, indépendamment les unes des autres.
# """

#V7
DEFINITIONS ="""\

Évalue uniquement la justice organisationnelle perçue dans le texte.
La justice correspond à un jugement normatif concernant ce qui est dû,
équitable, légitime, impartial, proportionné, honnête ou respectueux.
Elle ne doit pas être confondue avec :
- la qualité de service : performance, efficacité, rapidité, compétence,
  fiabilité, accessibilité ou simplicité ;
- la charge administrative : temps, effort, complexité, nombre de démarches ou documents demandés ;
- la satisfaction générale : expérience agréable ou désagréable sans jugement d''équité identifiable ;
- l''émotion seule : colère, frustration ou déception sans objet de justice clairement identifiable.

MÉTHODE DE DÉCISION
Pour chaque dimension, applique successivement les questions suivantes :
1. Le texte fournit-il un indice identifiable concernant une norme de justice ?
   - Non : score 0.
   - Oui : continuer.
   
2. À quelle dimension cet indice appartient-il ?
   - résultat accordé, refusé, retiré ou réclamé : distributive ;
   - règles et processus de décision : procédurale ;
   - traitement relationnel ou explications individualisées : interactionnelle.

3. La justice est-elle évaluée positivement ou négativement ?

4. L''évaluation est-elle modérée, score -1 ou +1, ou forte, score -2 ou +2 ?
Ne complète jamais les informations manquantes.
Ne suppose pas qu''un refus, un délai, une erreur, une absence de réponse ou une expérience négative est nécessairement injuste sans indice textuel suffisant.

1. JUSTICE DISTRIBUTIVE
La justice distributive concerne l'équité du résultat substantiel obtenu après la décision.

Elle porte notamment sur :
- le droit accordé, refusé, supprimé ou réduit ;
- le montant d''une allocation, d'un remboursement, d''une indemnisation ou d'une sanction ;
- la proportionnalité entre la situation de l''usager et le résultat ;
- la répartition du résultat entre des personnes comparables ;
- la réparation accordée après une erreur ou un préjudice.
Question test :
« L''usager conteste-t-il ou approuve-t-il le contenu même de ce qui lui est accordé, refusé, retiré ou réclamé ? »
Indices possibles :
- « je remplis les conditions mais mon droit a été refusé » ;
- « la somme versée est inférieure à ce qui m''est dû » ;
- « la pénalité est disproportionnée » ;
- « j'ai reçu la totalité du remboursement auquel j''avais droit » ;
- « d'autres personnes dans la même situation ont obtenu davantage ».

Ne code pas la justice distributive lorsque le texte porte uniquement sur :
- le délai de réception ;
- l'absence momentanée de traitement ;
- la difficulté à transmettre un dossier ;
- le dysfonctionnement d'un site ;
- l'impossibilité de joindre un service ;
- le manque d'explication, sans contestation du résultat lui-même.

Un résultat défavorable n'est pas automatiquement injuste.

L'absence de réception d'un document ne suffit pas à établir une injustice distributive si le texte ne conteste pas explicitement ou implicitement le droit au résultat.
L’acceptation d’une demande d’aménagement, d’un changement de date ou d’une exception relève généralement de la justice procédurale, car elle concerne la flexibilité ou l’adaptation du processus. Elle ne relève de la justice distributive que si le texte évalue le contenu substantiel d’un droit, d’un montant, d’une prestation, d’une sanction ou d’une réparation.

2. JUSTICE PROCÉDURALE

La justice procédurale concerne l''équité du processus utilisé pour prendre, appliquer, réexaminer ou corriger une décision.

Elle porte notamment sur :
- la cohérence et la stabilité des règles ;
- l'application identique des règles à des situations comparables ;
- l'impartialité et l''absence de favoritisme ;
- la possibilité de présenter son point de vue ;
- la possibilité de contester ou de faire appel ;
- le réexamen d''une décision ;
- la correction effective d''une erreur ;
- la prévisibilité des critères de décision ;
- l'application des règles annoncées ;
- la prise en compte pertinente de la situation de l''usager.
Question test :
« Le texte permet-il d''évaluer si la décision a été prise ou réexaminée selon des règles équitables ? »

Indices possibles :
- « personne ne m'a permis de fournir mes justificatifs » ;
- « mon recours n'a jamais été examiné » ;
- « les règles changent selon l''interlocuteur » ;
- « mon dossier a été traité différemment de celui d'une personne dans la même situation » ;
- « l'administration a reconnu puis corrigé son erreur » ;
- « j'ai pu contester la décision et mon dossier a été réexaminé ».

Ne code pas la justice procédurale lorsque le texte mentionne uniquement :
- une procédure longue ;
- un formulaire compliqué ;
- un site lent ou défaillant ;
- trop de documents demandés ;
- une démarche facile, fluide ou rapide ;
- une information générale claire ;
- un service injoignable.
Ces éléments relèvent d'abord de la qualité de service ou de la charge administrative.
Ils ne deviennent procéduraux que si le texte établit un lien avec une norme de justice, par exemple :

- impossibilité durable de faire valoir ses droits ;
- absence de recours ;
- refus d'examiner des preuves ;
- erreur connue mais non corrigée ;
- traitement incohérent entre usagers ;
- règles appliquées de manière arbitraire.
Une lenteur, une absence de réponse, une panne ou une difficulté d’accès ne constitue pas, à elle seule, une injustice procédurale. Cependant, elle peut devenir procédurale lorsque le texte indique qu’elle empêche concrètement et durablement l’usager d’exercer un droit, de respecter une obligation, de présenter sa demande, de fournir ses preuves, de contester une décision ou d’obtenir l’examen de son dossier. Il n’est pas nécessaire que l’usager emploie explicitement les mots « juste », « injuste » ou « équitable » si la contradiction normative est clairement identifiable dans le texte.

3. JUSTICE INTERACTIONNELLE

La justice interactionnelle concerne le traitement reçu dans une interaction concrète avec un agent ou un service.
Elle comporte deux facettes.
A. Justice interpersonnelle
Elle porte sur :
- le respect ;
- la politesse ;
- la dignité ;
- l'écoute ;
- l'absence de mépris, de condescendance, d'humiliation ou d'agressivité ;
- la considération accordée à la personne.

B. Justice informationnelle
Elle porte sur :
- les explications individualisées concernant la situation de l''usager ;
- la justification d''une décision ;
- l'honnêteté de la communication ;
- les indications données sur les prochaines étapes ;
- l'absence de dissimulation ou d''informations contradictoires adressées personnellement à l'usager.
Question test :
« Le texte permet-il d'évaluer si l'usager a été traité avec respect et correctement informé sur sa situation particulière ? »

Indices possibles :
- « le conseiller a été méprisant » ;
- « on m''a parlé comme si j'étais coupable » ;
- « l'agente a pris le temps de m'écouter » ;
- « personne ne m'a expliqué pourquoi ma demande avait été refusée » ;
- « le conseiller m'a clairement expliqué la décision et les démarches possibles ».

Ne code pas la justice interactionnelle lorsque le texte porte uniquement sur :
- l''absence d''un contact humain ;
- un temps d'attente téléphonique ;
- un service difficile à joindre ;
- une page d'information générale insuffisante ;
- un message automatique ;
- un problème purement technique.
L''absence de réponse peut être interactionnelle uniquement si elle est décrite comme un refus manifeste d'informer, d'écouter ou de considérer la situation particulière de l'usager.

FRONTIÈRES ENTRE LES DIMENSIONS
- Le contenu de ce qui est accordé, refusé, retiré ou réclamé relève de la justice distributive.
- La manière dont la décision est prise, appliquée, contestée ou corrigée relève de la justice procédurale.
- La manière dont la personne est traitée et informée dans une interaction concrète relève de la justice interactionnelle.
- La performance technique ou opérationnelle relève de la qualité de service et doit recevoir 0 sur les trois dimensions lorsqu'aucune norme de justice n'est identifiable.

Un même passage peut activer plusieurs dimensions, mais chacune doit être justifiée par un élément distinct ou clairement identifiable du texte.
Ne propage pas automatiquement l'évaluation négative d'une dimension aux deux autres.

RÈGLES D'INTENSITÉ

Utilise -2 ou +2 uniquement lorsqu''au moins une des conditions suivantes est remplie :
- le jugement de justice est explicite et fortement formulé ;
- plusieurs indices convergents concernent la même dimension ;
- le comportement ou la décision est particulièrement grave ;
- le texte décrit une atteinte manifeste à un droit, à la dignité,
  à l'impartialité ou à la proportionnalité ;
- le texte emploie une formulation forte telle que « totalement injuste », « scandaleux », « humiliant », « arbitraire », « parfaitement équitable », ou un équivalent non ambigu.

Utilise -1 ou +1 lorsque :
- le jugement est implicite mais suffisamment identifiable ;
- un seul indice modéré est présent ;
- l''évaluation est claire, mais sans intensité extrême.
N''attribue pas -2 ou +2 uniquement parce que le texte est long, émotionnel ou très insatisfait.

EXEMPLES
Exemple 1 :
« Le site a planté trois fois, impossible de finaliser. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 2 :
« La démarche est longue et il faut fournir trop de documents. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 3 :
« Ma demande a été refusée, mais les critères annoncés montrent
que je n'étais pas éligible. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 4 :
« Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
Réponse :
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}

Exemple 5 :
« Le montant versé est très inférieur au montant auquel j'ai droit. »
Réponse :
{"distributive": -2, "procedurale": 0, "interactionnelle": 0}

Exemple 6 :
« On a refusé d'examiner les justificatifs que j'avais fournis. »
Réponse :
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}

Exemple 7 :
« Mon recours a été examiné et l'erreur a été corrigée. »
Réponse :
{"distributive": 0, "procedurale": 1, "interactionnelle": 0}

Exemple 8 :
« La démarche a été rapide et simple. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

Exemple 9 :
« Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
Réponse :
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}

Exemple 10 :
« Le conseiller a été méprisant. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": -2}

Exemple 11 :
« L'agente m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 2}

Exemple 12 :
« On a refusé ma demande sans jamais m'expliquer pourquoi. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": -1}

Exemple 13 :
« Le service ne répond jamais au téléphone. »
Réponse :
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}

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

    #V7
    system = """
    Tu dois coder la justice organisationnelle perçue dans une réclamation d'usager.
    Pour chacune des trois dimensions — distributive, procédurale et interactionnelle —
    attribue exactement un score entier parmi :
    - 0 : la dimension de justice n'est pas évoquée ou ne peut pas être établie
      à partir du texte ;
    - -1 : injustice plutôt négative, implicite ou d'intensité modérée ;
    - -2 : injustice très forte, explicite ou particulièrement grave ;
    - +1 : justice plutôt positive, implicite ou d'intensité modérée ;
    - +2 : justice très forte, explicite ou particulièrement marquée.
    Le score 0 signifie uniquement « dimension non établie ». Il ne signifie pas « expérience neutre ». Lorsqu'une dimension est clairement évoquée, n'utilise jamais 0 : choisis obligatoirement une valence positive ou négative.
    Ne déduis pas une injustice uniquement parce que l'expérience est négative.
    Une dimension ne doit être codée que si le texte contient un indice identifiable relatif à ce qui est dû, équitable, impartial, légitime, proportionné, respectueux ou correctement justifié.
    Réponds uniquement par un objet JSON valide, sans commentaire, sans justification et sans texte supplémentaire.
    """.strip()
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
