"""
Prompt V6 de notation de la justice organisationnelle — SOURCE UNIQUE DE VÉRITÉ.

Ce module ne charge AUCUN modèle : il contient le texte du prompt, le barème
autorisé et la fabrication des messages de chat. Les scripts de notation
(justice_court.py, etc.) importent BAREME, DIMS et build_messages : ils ne
redéfinissent jamais l'échelle localement, ce qui rend impossible la dérive
entre ce qui est demandé au modèle et ce qui est validé à la sortie.

Schéma de mesure — modifier BAREME suffit à propager le changement partout.
V6 : échelle UNIFIÉE, les quatre dimensions sont ternaires.
    -1 : dimension évoquée et jugée injuste
     0 : dimension non établie (non évoquée, ou évoquée sans jugement)
    +1 : dimension évoquée et jugée juste

Changement V5 -> V6 : les trois facettes passent de binaire (présence du thème)
à ternaire (valence du jugement). On gagne la direction du jugement, on perd
l'information « la réclamation parle de X sans le juger ».
"""

# --- Barème : seule définition de l'échelle dans tout le projet -----------------
BAREME = {
    "justice":     (-1, 0, 1),
    "resultat":    (-1, 0, 1),
    "procedure":   (-1, 0, 1),
    "interaction": (-1, 0, 1),
}

DIMS = list(BAREME)  # clés JSON, sans accents (parsing plus robuste)
VERSION = "V6"

# Gabarit JSON dérivé du barème : le format montré au modèle et les valeurs
# acceptées au parsing ne peuvent pas diverger.
FORMAT_JSON = "{" + ", ".join(
    f'"{d}": ' + "|".join(str(v) for v in vals) for d, vals in BAREME.items()
) + "}"

SYSTEM = """
Tu codes des réclamations d'usagers.

1. justice : -1 si l'usager exprime un sentiment d'injustice, +1 s'il exprime un
   sentiment de justice, 0 si aucun jugement n'est exprimé (0 = dimension non
   établie, pas expérience neutre).
2. resultat, procedure, interaction : même échelle, appliquée séparément à
   l'issue de la démarche, à la procédure elle-même et à l'interaction avec
   l'agent. -1 si l'usager juge cet aspect injuste, +1 s'il le juge juste,
   0 s'il n'en parle pas ou n'exprime aucun jugement dessus.
   Évalue chaque dimension indépendamment.

Réponds uniquement par un objet JSON valide, sans commentaire ni texte.
""".strip()

DEFINITIONS = """
La justice est le jugement de ce qui est conforme au droit, ce qui est équitable,
intègre, vertueux. C'est l'exigence morale de respecter les droits de chacun.
""".strip()


def valider(dim: str, v):
    """Renvoie l'entier s'il appartient au barème de la dimension, sinon None.

    Aucune imputation : une valeur hors barème (2, -3, "oui"…) est une erreur du
    modèle, pas un 0. On préfère un trou mesurable à une valeur inventée.
    """
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v in BAREME.get(dim, ()) else None


def build_messages(text: str):
    """Retourne les messages de chat (commun à tous les backends)."""
    text = "" if text is None else str(text)
    user = (
        f"Définition :\n{DEFINITIONS}\n\n"
        f'Texte à évaluer :\n"""{text}"""\n\n'
        "Réponds exactement dans ce format JSON :\n"
        f"{FORMAT_JSON}"
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


# --- Traçabilité --------------------------------------------------------------
# Empreinte du prompt effectivement chargé. Les scripts de notation l'impriment
# au démarrage et l'écrivent dans le CSV de sortie : on peut ainsi prouver quelle
# version du prompt a produit quels scores, et détecter immédiatement un fichier
# désynchronisé entre le poste de travail et le serveur de calcul.
import hashlib as _hashlib

EMPREINTE = _hashlib.md5(
    (SYSTEM + DEFINITIONS + FORMAT_JSON).encode("utf-8")
).hexdigest()[:8]
SIGNATURE = f"{VERSION}-{EMPREINTE}"

if __name__ == "__main__":
    print(f"signature : {SIGNATURE}")
    print(f"dimensions : {DIMS}")
    print(f"barème     : {BAREME}")
    for m in build_messages("EXEMPLE"):
        print(f"\n--- {m['role']} ---\n{m['content']}")
