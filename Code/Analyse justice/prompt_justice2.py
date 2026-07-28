"""
Prompt V5 de notation de la justice organisationnelle — SOURCE UNIQUE DE VÉRITÉ.

Ce module ne charge AUCUN modèle : il ne contient que le texte du prompt et la
fabrication des messages de chat.

Schéma de mesure :
    justice                          : -1 (injuste) | 0 (non établie) | +1 (juste)
    resultat / procedure / interaction : 0 (non) | 1 (oui)
"""

DIMS = ["justice", "resultat", "procedure", "interaction"]  # clés JSON sans accents

SYSTEM = """
Tu codes des réclamations d'usagers.

1. justice : -1 si l'usager exprime un sentiment d'injustice, +1 s'il exprime un
   sentiment de justice, 0 si aucun jugement n'est exprimé (0 = dimension non
   établie, pas expérience neutre).
2. resultat, procedure, interaction : 1 si la réclamation porte respectivement sur
   l'issue de la démarche, sur la procédure elle-même, sur l'interaction avec
   l'agent ; 0 sinon. Plusieurs peuvent valoir 1.

Réponds uniquement par un objet JSON valide, sans commentaire ni texte.
""".strip()

DEFINITIONS = """
La justice est le jugement de ce qui est conforme au droit, ce qui est équitable,
intègre, vertueux. C'est l'exigence morale de respecter les droits de chacun.
""".strip()


def build_messages(text: str):
    """Retourne les messages de chat (commun à tous les backends)."""
    text = "" if text is None else str(text)
    user = (
        f"Définition :\n{DEFINITIONS}\n\n"
        f'Texte à évaluer :\n"""{text}"""\n\n'
        "Réponds exactement dans ce format JSON :\n"
        '{"justice": -1|0|1, "resultat": 0|1, "procedure": 0|1, "interaction": 0|1}'
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]