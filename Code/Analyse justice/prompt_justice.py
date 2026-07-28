"""
Prompt V4 de notation de la justice organisationnelle — SOURCE UNIQUE DE VÉRITÉ.

Ce module ne charge AUCUN modèle : il ne contient que le texte du prompt et la
fabrication des messages de chat. Il est importé par le runner multi-modèles
(justice_multimodel_scoring.py) ET peut l'être par les scripts par-modèle, ce qui
évite la dérive de prompt qu'on a connue entre V1 et V4.

Si ta version V4 exacte diffère, colle-la ici : c'est le seul endroit à modifier.

Schéma de mesure — UN score entier par dimension :
    0  : dimension NON établie (ni évoquée, ni jugeable).  N'est PAS un neutre.
    -1 : dimension évoquée et jugée injuste.
    +1 : dimension évoquée et jugée juste.
"""

DIMS = ["distributive", "procedurale", "interactionnelle"]

# --- Règles générales (message système V4) -------------------------------------
SYSTEM = """
Tu dois coder la justice organisationnelle perçue dans une réclamation d'usager.
Pour chacune des trois dimensions — distributive, procédurale, interactionnelle —
attribue un score : 0, -1 (injuste) ou +1 (juste).
Le 0 signifie « dimension non établie », pas « expérience neutre ».

RÈGLES DE CODAGE (applique-les avant de décider) :
1. Défaut = 0. Ne mets une valence que si le texte porte un vrai JUGEMENT de
   justice/injustice sur la dimension, pas une simple description ou un récit.
2. Difficulté technique/informatique (site qui plante, page blanche, message
   d'erreur, bug, lenteur du site, déconnexions) = 0 sur les trois dimensions,
   sauf si un autre élément de justice est présent.
3. Simplicité, clarté, rapidité ou ergonomie d'un service (« simple »,
   « intuitif », « pratique », « bien déroulé », « formalités simples ») =
   confort d'usage, PAS une justice -> 0 pour cette seule raison.
4. Suggestion d'amélioration, question, étonnement, ou critique de la conception
   d'un formulaire = 0, sauf contestation explicite d'un traitement injuste.
5. Distributive = uniquement le RÉSULTAT / montant / droit obtenu ou REFUSÉ, au
   regard de ce qui est dû ou de ce qu'obtiennent d'autres usagers. Un droit nié
   ou une inégalité entre catégories d'usagers = distributive. Les délais et
   lenteurs n'en font PAS partie.
6. Procédurale vs interactionnelle : l'absence de réponse, de recours, de
   rendez-vous ou de traitement = PROCÉDURALE, jamais interactionnelle.
   L'interactionnelle exige une interaction humaine effective dont on juge le
   respect, le ton, la transparence ou l'effort fourni.
7. Ne déduis pas une injustice du seul fait que l'expérience est négative.

Réponds uniquement par un objet JSON valide, sans commentaire ni texte.
""".strip()

# --- Définitions + exemples (bloc utilisateur V4) ------------------------------
DEFINITIONS = """
La justice est le jugement de ce qui est conforme au droit, ce qui est équitable, intègre, vertueux. C'est l'exigence morale de respecter les droits de chacun.
La justice comporte trois dimensions non-exclusives : la justice distributive, la justice procédurale et la justice interactionnelle.

La justice distributive : jugement du résultat obtenu par rapport à ce qui est dû et de la distribution des ressources. Le résultat est-il proportionnel à celui obtenu par d'autres usagers ou catégories d'usagers ? Un droit refusé ou une inégalité de traitement entre catégories d'usagers relève de la distributive. Les délais, lenteurs et bugs n'en relèvent pas.

La justice procédurale : jugement de la procédure en amont du résultat. L'usager peut-il partager son opinion et participer ? Son avis est-il pris en compte ? La procédure entrave-t-elle l'accès à ses droits ? Existe-t-il un recours accessible, traité à temps ? Les réponses sont-elles adaptées ? La simplicité ou la rapidité perçues, comme les pannes techniques, ne sont pas des jugements procéduraux -> 0. L'absence de réponse ou de recours relève bien de la procédurale.

La justice interactionnelle : jugement de la transparence de la procédure et du respect envers l'usager. La décision est-elle justifiée et expliquée ? L'usager a-t-il reçu des excuses, des informations vraies, du respect, de la courtoisie, de l'attention, de la dignité, de l'empathie ? L'interlocuteur a-t-il fourni un effort pour résoudre le problème ? Elle suppose une interaction humaine effective : l'absence totale de réponse ou de contact relève de la procédurale, PAS de l'interactionnelle.

Exemples
Exemple 1 : « Le site a planté trois fois, impossible de finaliser. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 2 : « La démarche est longue et il faut fournir trop de documents. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 3 : « Ma demande a été refusée, mais les critères annoncés montrent que je n'étais pas éligible. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
Exemple 4 : « Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 5 : « Le montant versé est très inférieur au montant auquel j'ai droit. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 6 : « On a refusé d'examiner les justificatifs que j'avais fournis. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 7 : « Mon recours a été examiné et l'erreur a été corrigée. »
{"distributive": 0, "procedurale": 1, "interactionnelle": 0}
Exemple 8 : « La démarche a été rapide et simple. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 9 : « Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
{"distributive": 0, "procedurale": -1, "interactionnelle": -1}
Exemple 10 : « Le conseiller a été méprisant. »
{"distributive": 0, "procedurale": 0, "interactionnelle": -1}
Exemple 11 : « L'agent m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
Exemple 12 : « On a refusé ma demande sans jamais m'expliquer pourquoi. »
{"distributive": 0, "procedurale": 0, "interactionnelle": -1}
Exemple 13 : « Le service ne répond jamais au téléphone. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 14 : « Les délais d'attente sont déraisonnablement longs et m'empêchent d'accéder à mes droits. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 15 (UX positive) : « Votre site est simple et intuitif, ma démarche s'est très bien déroulée. Bravo. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 16 (UX positive) : « La procédure en ligne était très claire, tout s'est bien passé. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 17 (suggestion) : « Il serait pratique de pouvoir modifier ma date de retour directement en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 18 (étonnement/question) : « Je suis surprise de devoir déduire moi-même mes cotisations ; pourquoi n'est-ce pas automatique ? »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 19 (gêne légère + suggestion) : « Il est un peu compliqué de joindre le service ; il serait utile d'ajouter une prise de rendez-vous en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 20 (délai qui ne bloque pas un droit) : « Les délais de versement sont trop longs : je dois avancer les frais et attendre presque un an. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 21 (bug technique) : « Le site affiche une page blanche puis un message d'erreur, impossible de valider ma demande. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 22 (absence de réponse = procédurale) : « Aucune nouvelle depuis deux mois, impossible de joindre qui que ce soit, aucun retour. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 23 (droit refusé) : « La mairie n'a pas procédé à mon inscription sur les listes électorales : je suis privé de mon droit de vote. »
{"distributive": -1, "procedurale": -1, "interactionnelle": 0}
Exemple 24 (inégalité entre catégories d'usagers) : « Le service fonctionne pour les usagers de la capitale mais pas pour ceux de province. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 25 (interaction humaine positive) : « L'équipe m'a reçu avec gentillesse et professionnalisme, avec de bonnes explications. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
""".strip()


def build_messages(text: str):
    """Retourne les messages de chat (commun à tous les backends)."""
    text = "" if text is None else str(text)
    user = (
        f"Définitions :\n{DEFINITIONS}\n\n"
        f'Texte à évaluer :\n"""{text}"""\n\n'
        "Réponds exactement dans ce format JSON "
        "(chaque score = 0 si non établie, sinon -1 ou +1) :\n"
        '{"distributive": <score>, "procedurale": <score>, "interactionnelle": <score>}'
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
