"""
Codage des trois coûts administratifs de Moynihan (learning, compliance,
psychological) sur les verbatims JDMA, par plusieurs LLM successifs.

Une dimension à la fois : un prompt spécifique par dimension, trois passes
successives sur le corpus. Sortie ORDINALE sur quatre niveaux (0 = coût absent,
3 = coût très élevé). Les trois dimensions sont codées independamment : un
verbatim peut cumuler plusieurs coûts.

MODE TEST (par défaut)
----------------------
LIMIT vaut 40 : le script ne traite que les 40 premiers verbatims, mais charge
bel et bien chacun des modèles actifs. C'est le test de fumée à passer avant la
campagne complète : il révèle en une trentaine de minutes les erreurs de
chargement (mistral_common manquant, argument vLLM déprécié, OOM) et les
gabarits de conversation refusés, au lieu de les découvrir à 3 h du matin.

Quand LIMIT n'est pas nul, les fichiers de sortie sont automatiquement suffixés
(_test40). Sans ce garde-fou, un test écrirait JDMA_couts_10000__<modele>.csv
avec 40 lignes, et SKIP_EXISTING ferait ensuite sauter la vraie campagne.

Campagne complète :
    LIMIT=0 python JDMA_couts_multimodel.py

EXECUTION DATA-PARALLELE SUR 4 GPU
----------------------------------
Un seul clic (PyCharm : Run). Deux modes, choisis selon SHARD_ID :

  * SHARD_ID absent  -> ORCHESTRATEUR : decoupe le CSV en N_SHARDS tranches
        contiguës (10000 / 4 = 2500), relance ce meme fichier en sous-processus
        avec CUDA_VISIBLE_DEVICES=k, puis fusionne les sorties partielles.
  * SHARD_ID = k     -> WORKER : ne voit qu'un GPU, charge le modele dessus et
        ne traite que la tranche k.

Les modèles sont traités l'un après l'autre. Les quatre workers d'un modèle
doivent être terminés (donc leur mémoire GPU libérée) avant le suivant.

MOTEUR D'INFERENCE
------------------
vLLM avec batching continu : les verbatims d'un shard sont soumis en une seule
fois et vLLM les regroupe dynamiquement en batches sur le GPU. Decodage greedy
(temperature=0) : les sorties restent deterministes.

ATTENTION : le gabarit de conversation (build_conversation) diffère de celui de
JDMA_couts_V1.py. Les codages produits par V1 (JDMA_couts_10000.csv) ne sont
donc PAS comparables directement à ceux produits ici : gemma-4 doit être
recodé avec le nouveau gabarit pour que la comparaison inter-modèles porte bien
sur le modèle et non sur le prompt.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time

import pandas as pd

# ---------------------------------------------------------------------------
# 0. REPERTOIRE DE TRAVAIL
# ---------------------------------------------------------------------------
# PyCharm ne lance pas forcement le script depuis son propre dossier : on force
# le repertoire courant pour que les chemins relatifs resolvent toujours.
SCRIPT_PATH = os.path.abspath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_PATH)
os.chdir(SCRIPT_DIR)

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
# Les modèles seront exécutés l'un après l'autre.
# Pour chaque modèle, les quatre GPU travaillent en parallèle :
# une instance indépendante du modèle par GPU.
#
# Clés reconnues pour chaque modèle :
#
#   "multimodal"    : le modèle accepte des images ou des vidéos. On peut alors
#                     demander à vLLM de ne réserver aucune place pour ces
#                     modalités (voir MM_LIMIT).
#   "max_num_seqs"  : plafond de séquences traitées simultanément. Absent =
#                     valeur par défaut de vLLM (1024).
#   "gpu_mem_util"  : surcharge de GPU_MEM_UTIL pour ce seul modèle. Utile
#                     quand un modèle est nettement plus lourd que les autres.

MODELS = [
    {
        "id": "google/gemma-4-26B-A4B-it",
        "slug": "gemma4_26b_a4b",
        "multimodal": True,
    },
    {
        "id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "slug": "mistral_small_3_2_24b",
        "multimodal": True,
    },
    {
        "id": "Qwen/Qwen3.6-27B",
        "slug": "qwen3_6_27b",
        "multimodal": True,
        # Architecture hybride attention/Mamba : chaque séquence en décodage
        # consomme un bloc d'état Mamba, et il y en a nettement moins que les
        # 1024 séquences que vLLM réserverait par défaut. Sans ce plafond :
        #     ValueError: max_num_seqs (1024) exceeds available Mamba cache
        #     blocks (572). ... CUDA graph capture cannot proceed.
        # 512 laisse une marge : le nombre de blocs disponibles dépend de la
        # mémoire libre et varie donc d'une exécution à l'autre. Aucun effet
        # sur le débit ici, nos générations font 96 tokens au plus.
        "max_num_seqs": 512,
    },
    {
        # Remplace google/gemma-3-27b-it (retiré le 29/07/2026 : dépôt en accès
        # restreint avec approbation manuelle, 401 GatedRepoError).
        #
        # Modèle multilingue européen, version de décembre 2025 : même
        # génération que les trois autres, ce qui évite de confondre un écart
        # de famille avec un écart de génération. Le français fait partie de
        # ses langues de pré-entraînement, quand les autres restent
        # anglocentrés — argument recevable pour coder des récits
        # administratifs français.
        #
        # Architecture LlamaForCausalLM, la mieux supportée par vLLM.
        # 44,7 Go en bf16 : le plus léger du lot, aucun réglage mémoire requis.
        # Attention par groupes (8 têtes KV) : cache KV réduit.
        # Réserve : c'est aussi le plus petit (22 B contre 24 à 27 B).
        "id": "utter-project/EuroLLM-22B-Instruct-2512",
        "slug": "eurollm_22b_instruct_2512",
        "multimodal": False,
    },
]
INPUT_PATH = os.environ.get(
    "INPUT_PATH",
    "JDMA_emotions_echantillon_10000.csv",
)

# Le programme ajoutera automatiquement le nom du modèle :
#
# JDMA_couts_10000__gemma4_26b_a4b.csv
# JDMA_couts_10000__mistral_small_3_2_24b.csv
# JDMA_couts_10000__qwen3_6_27b.csv
# JDMA_couts_10000__eurollm_22b_instruct_2512.csv
BASE_OUTPUT_PATH = os.environ.get(
    "BASE_OUTPUT_PATH",
    "JDMA_couts_10000.csv",
)
TEXT_COL = "Description"
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "96"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "8000"))

# Un worker par GPU.
N_SHARDS = int(os.environ.get("N_SHARDS", "4"))
GPU_MEM_UTIL = float(os.environ.get("GPU_MEM_UTIL", "0.90"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))

# Exemple :
# GPU_IDS="0,1,2,3"
GPU_IDS = os.environ.get("GPU_IDS", "")

# Nombre de verbatims traités. 0 = tout le fichier.
# 40 = test de fumée : chaque modèle est chargé, presque rien n'est codé.
LIMIT = int(os.environ.get("LIMIT", "0"))

# Si le fichier final d'un modèle existe déjà, le modèle est ignoré.
SKIP_EXISTING = os.environ.get(
    "SKIP_EXISTING",
    "1",
).lower() in {"1", "true", "yes", "oui"}

# Si un modèle échoue, passer malgré tout au modèle suivant.
CONTINUE_ON_ERROR = os.environ.get(
    "CONTINUE_ON_ERROR",
    "1",
).lower() in {"1", "true", "yes", "oui"}

# Conserver les fichiers de shards après une fusion réussie.
KEEP_SHARDS = os.environ.get(
    "KEEP_SHARDS",
    "0",
).lower() in {"1", "true", "yes", "oui"}

# Télécharger les poids depuis Hugging Face avant de lancer les workers, pour
# que la progression du téléchargement soit lisible dans la console plutôt que
# noyée dans quatre journaux entrelacés. En cas d'échec on continue : chaque
# worker sait télécharger ce qui lui manque.
PREDOWNLOAD = os.environ.get(
    "PREDOWNLOAD",
    "1",
).lower() in {"1", "true", "yes", "oui"}

# Seuil de sorties correctement parsées en dessous duquel le modèle est
# considéré comme inexploitable pour la dimension en cours.
SEUIL_PARSING = float(os.environ.get("SEUIL_PARSING", "0.95"))

# Demander à vLLM de ne réserver aucune place pour les images et les vidéos
# (limit_mm_per_prompt) économise la mémoire de l'encodeur visuel, mais casse le
# profilage de certains modèles multimodaux : avec image=0, vLLM n'engendre
# aucun embedding visuel factice et le forward du modèle reçoit None.
# Observé sur gemma-4-26B-A4B-it :
#     AttributeError: 'NoneType' object has no attribute 'size'
#     (vllm/model_executor/models/gemma4_mm.py, pendant profile_run)
# L'option est donc désactivée par défaut : c'est une optimisation, pas une
# nécessité. Pour la tenter sur un modèle donné : MM_LIMIT=1.
MM_LIMIT = os.environ.get(
    "MM_LIMIT",
    "0",
).lower() in {"1", "true", "yes", "oui"}

# Plafond global de séquences simultanées. 0 = laisser vLLM décider.
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "0"))

# Variables transmises par l'orchestrateur aux workers.
SHARD_ID = os.environ.get("SHARD_ID")
ACTIVE_MODEL_ID = os.environ.get("ACTIVE_MODEL_ID")
ACTIVE_MODEL_SLUG = os.environ.get("ACTIVE_MODEL_SLUG")
ACTIVE_OUTPUT_PATH = os.environ.get("ACTIVE_OUTPUT_PATH")
ACTIVE_MULTIMODAL = os.environ.get("ACTIVE_MULTIMODAL", "1") == "1"

# Surcharges propres au modèle en cours, calculées par l'orchestrateur.
ACTIVE_MAX_NUM_SEQS = int(
    os.environ.get("ACTIVE_MAX_NUM_SEQS", str(MAX_NUM_SEQS))
)
ACTIVE_GPU_MEM_UTIL = float(
    os.environ.get("ACTIVE_GPU_MEM_UTIL", str(GPU_MEM_UTIL))
)


def base_output_effectif():
    """
    Ajoute un suffixe _testN quand LIMIT n'est pas nul.

    Garde-fou indispensable : sans lui, un test à 40 lignes produirait un
    fichier portant le nom de la campagne complète, que SKIP_EXISTING
    interpréterait ensuite comme « ce modèle est déjà fait ».
    """
    if not LIMIT:
        return BASE_OUTPUT_PATH
    racine, ext = os.path.splitext(BASE_OUTPUT_PATH)
    return f"{racine}_test{LIMIT}{ext or '.csv'}"


# Calculé de façon identique dans l'orchestrateur et dans les workers, puisque
# LIMIT et BASE_OUTPUT_PATH leur sont transmis par l'environnement.
BASE_OUTPUT = base_output_effectif()

# ---------------------------------------------------------------------------
# 2. LES TROIS PROMPTS (Moynihan, Herd & Harvey 2015)
# ---------------------------------------------------------------------------
TACHES = [
    {
        "dim": "apprentissage",
        "system": """
        Ce [texte] est la narration d'une expérience vécue avec une administration.
        Tu dois déterminer l'intensité du COÛT D'APPRENTISSAGE (learning cost).
        Un coût d'apprentissage correspond exclusivement aux efforts cognitifs nécessaires
        pour obtenir, rechercher, comprendre, interpréter ou vérifier les informations.
        Il mesure une difficulté de compréhension ou d’accès à l’information, et non 
        les autres difficultés administratives. 

        Attribue un score entier :
        0 : aucun coût d’apprentissage exprimé.
        Le texte peut décrire un problème administratif (retard, bug, attente, erreur, documents, 
        rendez-vous, etc.), mais aucune difficulté à rechercher, obtenir, comprendre ou 
        interpréter une information.
        1 : Léger effort de recherche ou de compréhension.
        Le locuteur raconte que l'information est difficile à trouver, peu visible ou
        demande quelques vérifications, mais la démarche reste compréhensible.
        2 : Difficulté importante pour comprendre la procédure ou identifier la bonne information.
        Le locuteur hésite, cherche longtemps, ne sait plus quelle démarche effectuer ou
        rencontre des informations contradictoires.
        3 : La difficulté d’information empêche ou bloque pratiquement la réalisation de la démarche.
        L’usager est incapable d’identifier la procédure, de comprendre les consignes ou doit abandonner 
        faute d’information compréhensible.
        
        Réponds uniquement par un objet JSON valide : {"apprentissage": 0}
        """.strip(),

        "exemples": [
            ("Je ne savais pas quel document fournir.", 1),
            ("Personne n'a su me dire quel service était compétent et les informations sur le site étaient contradictoires.",
             2),
            ("Après des semaines de recherches, plusieurs appels et des informations contradictoires, je ne sais toujours pas comment faire ma demande.",
             3),
            ("J'ai dû me déplacer trois fois au guichet pour déposer mon dossier.", 0),
        ],
    },
    {
        "dim": "conformite",
        "system": """
        Ce [texte] est la narration d'une expérience vécue avec une administration.
        Tu dois déterminer l'intensité du COÛT DE CONFORMITÉ (compliance cost).

        Un coût de conformité correspond aux efforts matériels, temporels et physiques engagés pour se conformer
        aux exigences administratives : remplir des formulaires, réunir et fournir des
        justificatifs, se déplacer, attendre, relancer, payer des frais, subir des délais,
        répéter une démarche à cause d'un dysfonctionnement.

        Attribue un score entier :
        0 : aucun coût de conformité exprimé.
        1 : coût faible.
        Une démarche ou une contrainte ponctuelle est évoquée, avec un effort limité
        2 : coût modéré.
        Plusieurs démarches, un délai important, des relances, ou des
        efforts significatifs sont décrits.
        3 : coût élevé.
        Le coût est particulièrement important ou cumulatif : nombreuses démarches,
        délais très longs, multiples répétitions ou conséquences
        importantes

        Réponds uniquement par un objet JSON valide :
        {"conformite": 0}
        """.strip(),

        "exemples": [
            ("Le conseiller était méprisant.", 0),
            ("J'ai dû fournir un justificatif supplémentaire pour compléter mon dossier.", 1),
            ("J'ai appelé plusieurs fois, renvoyé les documents et attendu trois mois avant d'obtenir une réponse.", 2),
            ("Après huit mois, plusieurs déplacements et quatre dossiers déposés, ma demande n'est toujours pas traitée.",
             3),
        ],
    },
    {
        "dim": "psychologique",
        "system": """
        Ce [texte] est la narration d'une expérience vécue avec une administration.
        Tu dois déterminer l'intensité du COÛT PSYCHOLOGIQUE (psychological cost).
    
        Le coût psychologique correspond aux conséquences de la démarche administrative
        sur l’état psychique, le sentiment de contrôle, la confiance en sa capacité à agir, 
        la dignité ou le bien-être du locuteur.
        Attribue un score entier :
        0 : aucun coût psychologique exprimé.
        1 : La démarche provoque une gêne limitée ou un désagrément passager, 
        sans modifier durablement la manière dont la personne vit la situation.
        2 : La démarche affecte nettement la personne. Elle réduit son sentiment de contrôle, 
        complique sa capacité à faire face à la situation ou altère son bien-être de manière 
        manifeste.
        3 : La démarche entraîne une atteinte importante au bien-être, à la dignité, à l’autonomie 
        ou à la capacité de faire face aux conséquences de la situation.

        Réponds uniquement par un objet JSON valide :
        {"psychologique": 0}
        """.strip(),

        "exemples": [
            ("Le dossier a mis deux mois à être traité.", 0),
            ("Cette situation devient pénible à vivre et j'appréhende désormais chaque nouvelle démarche administrative.", 1),
            ("À force de devoir tout recommencer, je n'ai plus le sentiment de maîtriser la situation et cela affecte fortement mon quotidien.", 2),
            ("Cette succession de démarches m'a complètement fait renoncer. Je n'ai plus la force de poursuivre et j'ai abandonné toutes mes démarches.", 3)
        ],
    }
]

VALEURS = (0, 1, 2, 3)

# ---------------------------------------------------------------------------
# 3. PARSING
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
            v = data[dim]
            if isinstance(v, bool) or not isinstance(v, (int, str)):
                return None
            try:
                v = int(str(v).strip())
            except ValueError:
                return None
            return v if v in VALEURS else None
    return None


# ---------------------------------------------------------------------------
# 3 bis. CONSTRUCTION DES CONVERSATIONS
# ---------------------------------------------------------------------------
def build_conversation(tache, text):
    exemples = "\n".join(
        f'Texte : """{texte}"""\n'
        f'Réponse : {{"{tache["dim"]}": {score}}}'
        for texte, score in tache["exemples"]
    )

    return [
        {
            "role": "system",
            "content": (
                tache["system"]
                + "\n\nExemples correctement formatés :\n"
                + exemples
            ),
        },
        {
            "role": "user",
            "content": (
                f'Texte à évaluer :\n"""{text}"""\n\n'
                "Réponds uniquement par un objet JSON valide contenant "
                "un entier parmi 0, 1, 2 ou 3.\n"
                f'Format attendu : {{"{tache["dim"]}": 0}}'
            ),
        },
    ]


# Mémorise, pour la durée du processus, si le moteur accepte
# chat_template_kwargs. Evite de resoumettre inutilement un batch entier de
# 2500 conversations à chaque dimension quand le modèle ne le supporte pas.
_SUPPORTE_THINKING_KW = None


def chat_batch(llm, conversations, sampling_params, use_tqdm=True):
    """
    llm.chat() sur une liste de conversations.

    On demande d'abord la désactivation du raisonnement (enable_thinking=False).
    C'est décisif pour les modèles à chaîne de pensée : avec MAX_NEW_TOKENS=96,
    une réflexion non désactivée consomme tout le budget de génération et le
    JSON final n'est jamais émis. Si le gabarit du modèle ne connaît pas cet
    argument, on retombe sur un appel standard.
    """
    global _SUPPORTE_THINKING_KW

    if _SUPPORTE_THINKING_KW is not False:
        try:
            sortie = llm.chat(
                conversations,
                sampling_params,
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=use_tqdm,
            )
            _SUPPORTE_THINKING_KW = True
            return sortie
        except (TypeError, ValueError) as exc:
            if _SUPPORTE_THINKING_KW is True:
                # L'argument avait déjà été accepté : l'erreur vient d'ailleurs.
                raise
            _SUPPORTE_THINKING_KW = False
            print(
                "chat_template_kwargs refusé par ce modèle "
                f"({type(exc).__name__}: {exc}).\n"
                "Repli sur un appel standard. Surveille le taux de parsing : "
                "si le modèle raisonne, 96 tokens ne suffiront pas.",
                flush=True,
            )

    return llm.chat(
        conversations,
        sampling_params,
        use_tqdm=use_tqdm,
    )


# ---------------------------------------------------------------------------
# 4. DECOUPAGE EN SHARDS ET CHEMINS DE SORTIE
# ---------------------------------------------------------------------------
def bornes_shards(n_lignes, n_shards):
    """Decoupe [0, n_lignes) en n_shards tranches contiguës de taille aussi
    egale que possible. 10000 / 4 -> (0,2500) (2500,5000) (5000,7500) (7500,10000)."""
    base, reste = divmod(n_lignes, n_shards)
    bornes, debut = [], 0
    for k in range(n_shards):
        taille = base + (1 if k < reste else 0)
        bornes.append((debut, debut + taille))
        debut += taille
    return bornes


def output_path_for_model(model_slug):
    """
    Transforme :
        JDMA_couts_10000.csv

    en :
        JDMA_couts_10000__mistral_small_3_2_24b.csv

    (ou JDMA_couts_10000_test40__mistral_small_3_2_24b.csv en mode test)
    """
    racine, ext = os.path.splitext(BASE_OUTPUT)

    if not ext:
        ext = ".csv"

    return f"{racine}__{model_slug}{ext}"


def log_path_for_model(model_slug, shard=None):
    """
    Un journal par shard : quatre workers qui écrivent en même temps dans un
    seul fichier produisent des lignes entrelacées, illisibles au débogage.
    """
    racine, _ = os.path.splitext(BASE_OUTPUT)
    if shard is None:
        return f"{racine}__{model_slug}.log"
    return f"{racine}__{model_slug}.shard{shard}.log"


def chemin_shard(k, output_path=None):
    """
    Renvoie le chemin du shard k pour le modèle actuellement exécuté.
    """
    output_path = output_path or ACTIVE_OUTPUT_PATH
    if not output_path:
        raise RuntimeError(
            "ACTIVE_OUTPUT_PATH n'est pas défini dans le worker."
        )
    racine, ext = os.path.splitext(output_path)
    return f"{racine}.shard{k}{ext}"


def charger_corpus():
    """Lecture commune orchestrateur / worker, pour que le decoupage soit
    calcule exactement de la meme facon des deux cotes."""
    df = pd.read_csv(INPUT_PATH)
    if LIMIT:
        df = df.head(LIMIT).copy()
    return df


def duree_lisible(secondes):
    secondes = int(secondes)
    heures, reste = divmod(secondes, 3600)
    minutes, sec = divmod(reste, 60)
    if heures:
        return f"{heures} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {sec:02d} s"
    return f"{sec} s"


# ---------------------------------------------------------------------------
# 5. CHARGEMENT DU MODELE (tolérant aux versions de vLLM)
# ---------------------------------------------------------------------------
# Les arguments ci-dessous ont changé de statut selon les versions de vLLM :
# config_format et load_format sont dépréciés dans le moteur V1, et
# limit_mm_per_prompt n'accepte pas les mêmes modalités selon les modèles. On
# dégrade progressivement plutôt que d'échouer sur un détail d'API.
_ARGS_AJUSTABLES = (
    "config_format",
    "load_format",
    "tokenizer_mode",
    "limit_mm_per_prompt",
)

# Une erreur de mémoire ne se règle pas en retirant un argument : réessayer
# coûterait plusieurs minutes pour rien.
_MOTS_MEMOIRE = (
    "out of memory",
    "no available memory",
    "gpu_memory_utilization",
    "kv cache",
    "insufficient memory",
)


def _cle_fautive(message, kwargs):
    """
    Identifie l'argument responsable de l'erreur, ou None si l'erreur n'a rien
    à voir avec eux (mémoire insuffisante, architecture inconnue...).

    On exige que l'argument soit effectivement présent dans kwargs : sinon un
    message d'erreur contenant par hasard le mot « image » déclencherait des
    tentatives inutiles, coûteuses en minutes sur un modèle de 50 Go.
    """
    message = message.lower()

    if any(mot in message for mot in _MOTS_MEMOIRE):
        return None

    for cle in _ARGS_AJUSTABLES:
        if cle in kwargs and cle in message:
            return cle

    modalites = kwargs.get("limit_mm_per_prompt") or {}
    for modalite in ("video", "image"):
        if modalite in modalites and modalite in message:
            return modalite

    # Filet de sécurité : limit_mm_per_prompt fait échouer certains modèles
    # multimodaux loin de l'endroit où il est lu, avec une erreur qui ne le
    # nomme pas (AttributeError sur None pendant le profilage). Dès que cet
    # argument est en jeu, on le soupçonne en dernier recours.
    if "limit_mm_per_prompt" in kwargs:
        return "limit_mm_per_prompt"

    return None


def _variante_bannie(kwargs, bannies):
    """Une variante qui contient un argument déjà refusé est inutile à tester."""
    modalites = kwargs.get("limit_mm_per_prompt") or {}
    for banni in bannies:
        if banni in _ARGS_AJUSTABLES and banni in kwargs:
            return True
        if banni in modalites:
            return True
    return False


def _variantes_kwargs(base, model_id, multimodal):
    """Liste ordonnée de jeux d'arguments, du plus complet au plus neutre."""
    if model_id.startswith("mistralai/"):
        variantes_mistral = [
            dict(
                tokenizer_mode="mistral",
                config_format="mistral",
                load_format="mistral",
            ),
            dict(tokenizer_mode="mistral"),
            dict(),
        ]
    else:
        variantes_mistral = [dict()]

    if multimodal and MM_LIMIT:
        variantes_mm = [
            {"image": 0, "video": 0},
            {"image": 0},
            None,
        ]
    else:
        variantes_mm = [None]

    variantes = []
    for extra in variantes_mistral:
        for mm in variantes_mm:
            kwargs = dict(base)
            kwargs.update(extra)
            if mm is not None:
                kwargs["limit_mm_per_prompt"] = mm
            variantes.append(kwargs)
    return variantes


def llm_avec_trace(LLM, kwargs, specifiques):
    debut = time.time()
    llm = LLM(**kwargs)
    print(
        f"Modèle chargé en {duree_lisible(time.time() - debut)} "
        f"(arguments spécifiques : {specifiques or 'aucun'})",
        flush=True,
    )
    return llm


def charger_llm(model_id, multimodal):
    from vllm import LLM

    base = dict(
        model=model_id,
        tensor_parallel_size=1,  # 1 GPU par shard : aucune comm inter-GPU
        dtype="bfloat16",
        gpu_memory_utilization=ACTIVE_GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        trust_remote_code=True,
    )

    if ACTIVE_MAX_NUM_SEQS:
        base["max_num_seqs"] = ACTIVE_MAX_NUM_SEQS

    variantes = _variantes_kwargs(base, model_id, multimodal)
    bannies = set()
    numero = 0

    for kwargs in variantes:
        # Toute variante réintroduisant un argument déjà refusé échouerait de
        # la même façon : on l'écarte sans la tester.
        if _variante_bannie(kwargs, bannies):
            continue

        numero += 1
        specifiques = {
            cle: valeur
            for cle, valeur in kwargs.items()
            if cle not in base
        }
        if numero > 1:
            print(
                f"Tentative {numero} de chargement, "
                f"arguments spécifiques : {specifiques or 'aucun'}",
                flush=True,
            )
        try:
            return llm_avec_trace(LLM, kwargs, specifiques)
        except Exception as exc:
            # Volontairement large : une option refusée par vLLM peut remonter
            # sous n'importe quel type, y compris une AttributeError levée dans
            # le forward du modèle pendant le profilage.
            fautive = _cle_fautive(str(exc), kwargs)
            if fautive is None:
                # Erreur sans rapport avec ces arguments (mémoire insuffisante,
                # architecture inconnue...) : inutile d'insister, chaque
                # tentative coûte plusieurs minutes.
                raise
            bannies.add(fautive)
            print(
                f"Argument vLLM non supporté : {fautive} "
                f"({type(exc).__name__}: {exc}). Nouvelle tentative dégradée.",
                flush=True,
            )

    raise RuntimeError(
        f"Aucune combinaison d'arguments n'a permis de charger {model_id} "
        f"(arguments refusés : {sorted(bannies)})."
    )


# ---------------------------------------------------------------------------
# 6. MODE WORKER — un seul GPU, une seule tranche, un seul modèle
# ---------------------------------------------------------------------------
def run_worker(shard_id):
    """
    Chaque worker :

    - ne voit qu'un seul GPU ;
    - charge un seul modèle ;
    - traite un seul shard ;
    - effectue les trois dimensions successivement.
    """
    if not ACTIVE_MODEL_ID:
        raise SystemExit(
            "ACTIVE_MODEL_ID absent dans l'environnement du worker."
        )
    if not ACTIVE_OUTPUT_PATH:
        raise SystemExit(
            "ACTIVE_OUTPUT_PATH absent dans l'environnement du worker."
        )

    df_total = charger_corpus()
    debut, fin = bornes_shards(
        len(df_total),
        N_SHARDS,
    )[shard_id]
    df = df_total.iloc[debut:fin].copy()
    # Permet de rétablir exactement l'ordre initial au moment de la fusion.
    df["_ordre"] = range(debut, fin)
    gpu_physique = os.environ.get(
        "CUDA_VISIBLE_DEVICES",
        "?",
    )
    print(
        f"Modèle : {ACTIVE_MODEL_ID}\n"
        f"Shard : {shard_id}\n"
        f"GPU physique : {gpu_physique}\n"
        f"Lignes : {debut} à {fin - 1}\n"
        f"Nombre de verbatims : {len(df)}",
        flush=True,
    )

    # Imports effectués seulement dans le worker : CUDA_VISIBLE_DEVICES est
    # donc déjà défini au moment où vLLM initialise CUDA.
    try:
        llm = charger_llm(
            ACTIVE_MODEL_ID,
            ACTIVE_MULTIMODAL,
        )
    except Exception as exc:
        print(
            f"Échec du chargement de {ACTIVE_MODEL_ID} : "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        raise

    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=MAX_NEW_TOKENS,
    )
    textes = [
        ("" if pd.isna(t) else str(t))[:MAX_CHARS]
        for t in df[TEXT_COL]
    ]
    idx_pleins = [
        i
        for i, texte in enumerate(textes)
        if texte.strip()
    ]

    # Une seule barre de progression : quatre workers affichant leur barre en
    # même temps rendent la console et les journaux illisibles.
    afficher_progression = shard_id == 0

    for numero_dimension, tache in enumerate(TACHES, start=1):
        dim = tache["dim"]
        debut_dim = time.time()
        print(
            f"\nDimension {numero_dimension}/{len(TACHES)} : {dim}",
            flush=True,
        )
        conversations = [
            build_conversation(
                tache,
                textes[i],
            )
            for i in idx_pleins
        ]
        print(
            f"{len(conversations)} textes soumis à vLLM",
            flush=True,
        )
        codes = [None] * len(textes)
        exemples_echecs = []
        if conversations:
            outputs = chat_batch(
                llm,
                conversations,
                sampling_params,
                use_tqdm=afficher_progression,
            )
            for i, out in zip(idx_pleins, outputs):
                try:
                    reply = out.outputs[0].text
                    codes[i] = parse_reply(reply, dim)
                    if codes[i] is None and len(exemples_echecs) < 3:
                        exemples_echecs.append(reply[:200])
                except Exception as exc:
                    numero_ligne = debut + i + 1
                    print(
                        f"Ligne {numero_ligne} : "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )

        df[dim] = codes
        n_ok = sum(code is not None for code in codes)
        n_attendus = len(idx_pleins)
        n_echecs = n_attendus - n_ok
        taux_reussite = n_ok / n_attendus if n_attendus else 1.0

        print(
            f"{dim} : {n_ok}/{n_attendus} codés "
            f"({taux_reussite:.1%}, {n_echecs} échecs de parsing) "
            f"en {duree_lisible(time.time() - debut_dim)}",
            flush=True,
        )

        # Sauvegarde AVANT le contrôle de qualité : si le modèle est déclaré
        # inexploitable sur cette dimension, les dimensions déjà codées restent
        # sur le disque et peuvent être inspectées.
        df.to_csv(
            chemin_shard(
                shard_id,
                ACTIVE_OUTPUT_PATH,
            ),
            index=False,
            encoding="utf-8-sig",
        )

        if taux_reussite < SEUIL_PARSING:
            for exemple in exemples_echecs:
                print(
                    f"Sortie non parsée (extrait) : {exemple!r}",
                    flush=True,
                )
            raise RuntimeError(
                f"Trop de sorties invalides pour {ACTIVE_MODEL_ID}, "
                f"dimension {dim} : {n_ok}/{n_attendus} "
                f"({taux_reussite:.1%}, seuil {SEUIL_PARSING:.0%})."
            )

    print(
        f"\nShard {shard_id} terminé : "
        f"{chemin_shard(shard_id, ACTIVE_OUTPUT_PATH)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 7. CONTROLES PREALABLES ET PRE-TELECHARGEMENT
# ---------------------------------------------------------------------------
def preflight(models):
    """
    Contrôles faits une seule fois, avant tout chargement de modèle.
    Objectif : ne pas découvrir un paquet manquant après trois heures de calcul.
    """
    avertissements = []

    if not os.path.exists(INPUT_PATH):
        raise SystemExit(
            f"Fichier d'entrée introuvable : {INPUT_PATH}"
        )

    colonnes = pd.read_csv(INPUT_PATH, nrows=1).columns
    if TEXT_COL not in colonnes:
        raise SystemExit(
            f"Colonne {TEXT_COL!r} absente de {INPUT_PATH}. "
            f"Colonnes disponibles : {list(colonnes)}"
        )

    try:
        import vllm  # noqa: F401
        print(
            f"vLLM version {getattr(vllm, '__version__', 'inconnue')}",
            flush=True,
        )
    except ImportError:
        raise SystemExit(
            "vLLM n'est pas installé dans cet environnement Python."
        )

    if any(m["id"].startswith("mistralai/") for m in models):
        try:
            import mistral_common  # noqa: F401
        except ImportError:
            avertissements.append(
                "mistral_common n'est pas installé : le chargement de "
                "Mistral-Small échouera (tokenizer_mode='mistral'). "
                "Corrige avec : pip install mistral_common"
            )
        jeton = any(
            os.environ.get(cle)
            for cle in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
        ) or os.path.exists(
            os.path.expanduser("~/.cache/huggingface/token")
        )
        if not jeton:
            avertissements.append(
                "Aucun jeton Hugging Face détecté. Les dépôts mistralai/ sont "
                "soumis à acceptation de conditions : exporte HF_TOKEN."
            )

    for message in avertissements:
        print(f"\nAVERTISSEMENT : {message}", flush=True)

    return avertissements


def predownload(model):
    """
    Rapatrie les poids une seule fois, avant de lancer les quatre workers.

    Sans cela les quatre workers demandent simultanément le même dépôt : ils se
    bloquent mutuellement sur les verrous du cache Hugging Face et la
    progression du téléchargement est noyée dans quatre journaux entrelacés.

    On exclut le format de poids inutile : Mistral-Small publie à la fois
    consolidated.safetensors (format mistral) et dix shards transformers, soit
    près de 100 Go si l'on télécharge les deux.
    """
    if not PREDOWNLOAD:
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "huggingface_hub indisponible : pré-téléchargement ignoré.",
            flush=True,
        )
        return

    if model["id"].startswith("mistralai/"):
        ignore = ["model-*.safetensors", "model.safetensors.index.json"]
    else:
        ignore = ["consolidated.safetensors", "*.pth", "*.gguf", "original/*"]

    print(
        f"Pré-téléchargement de {model['id']} (exclusions : {ignore})",
        flush=True,
    )
    debut = time.time()
    try:
        snapshot_download(
            model["id"],
            ignore_patterns=ignore,
        )
        print(
            "Poids disponibles localement "
            f"({duree_lisible(time.time() - debut)}).",
            flush=True,
        )
    except Exception as exc:
        print(
            f"Pré-téléchargement impossible "
            f"({type(exc).__name__}: {exc}). "
            "Les workers téléchargeront eux-mêmes.",
            flush=True,
        )


def nettoyer_shards(output_path, silencieux=True):
    """
    Supprime les shards d'une exécution précédente pour ce modèle.

    Le ménage ne doit jamais faire échouer une exécution par ailleurs réussie :
    un fichier verrouillé (ouvert dans un tableur), un montage en lecture seule
    ou des droits insuffisants produisent un avertissement, pas une exception.
    """
    supprimes = 0
    echecs = []
    for k in range(N_SHARDS):
        chemin = chemin_shard(k, output_path)
        try:
            os.remove(chemin)
            supprimes += 1
        except FileNotFoundError:
            pass
        except OSError as exc:
            echecs.append(f"{chemin} ({type(exc).__name__})")

    if supprimes and not silencieux:
        print(
            f"{supprimes} shard(s) d'une exécution précédente supprimé(s).",
            flush=True,
        )
    if echecs:
        print(
            "Shards non supprimés (à effacer à la main) : "
            + ", ".join(echecs),
            flush=True,
        )
    return supprimes


# ---------------------------------------------------------------------------
# 8. JOURNALISATION DES WORKERS
# ---------------------------------------------------------------------------
def _relais_sortie(proc, prefixe, log_path):
    """
    Recopie la sortie du worker :
    - dans la console PyCharm ;
    - dans un fichier .log propre au shard.
    """
    with open(
        log_path,
        "w",
        encoding="utf-8",
        buffering=1,
    ) as log_file:
        for ligne in proc.stdout:
            ligne = ligne.rstrip()
            print(
                f"{prefixe} {ligne}",
                flush=True,
            )
            log_file.write(
                ligne + "\n"
            )


def run_one_model(model, numero, total):
    """
    Lance un modèle sur les quatre GPU et attend sa fin avant de rendre
    la main à la boucle extérieure.
    """
    model_id = model["id"]
    model_slug = model["slug"]
    multimodal = model.get("multimodal", False)
    max_num_seqs = model.get("max_num_seqs", MAX_NUM_SEQS)
    gpu_mem_util = model.get("gpu_mem_util", GPU_MEM_UTIL)

    output_path = output_path_for_model(
        model_slug
    )

    reglages = f"gpu_mem_util={gpu_mem_util}"
    if max_num_seqs:
        reglages += f", max_num_seqs={max_num_seqs}"

    print(
        "\n"
        + "=" * 80
        + f"\nMODÈLE {numero}/{total}"
        + f"\nID     : {model_id}"
        + f"\nRÉGLAGE: {reglages}"
        + f"\nSORTIE : {output_path}"
        + f"\nLOGS   : {log_path_for_model(model_slug, 0)} "
        + f"... shard{N_SHARDS - 1}"
        + "\n"
        + "=" * 80,
        flush=True,
    )

    if SKIP_EXISTING and os.path.exists(output_path):
        print(
            f"Fichier final déjà présent : {output_path}\n"
            "Modèle ignoré.",
            flush=True,
        )
        return True, 0.0

    # Shards laissés par une exécution précédente ayant échoué : on repart
    # propre, sinon ils s'accumulent et brouillent le diagnostic.
    nettoyer_shards(output_path, silencieux=False)

    predownload(model)

    df_total = charger_corpus()
    n = len(df_total)

    bornes = bornes_shards(
        n,
        N_SHARDS,
    )

    gpus = [
        gpu.strip()
        for gpu in GPU_IDS.split(",")
        if gpu.strip()
    ]

    if not gpus:
        gpus = [
            str(k)
            for k in range(N_SHARDS)
        ]

    if len(gpus) != N_SHARDS:
        raise RuntimeError(
            f"GPU_IDS={GPU_IDS!r} fournit {len(gpus)} GPU, "
            f"mais N_SHARDS={N_SHARDS}."
        )

    repartition = ", ".join(
        f"GPU {gpus[k]}={fin - debut}"
        for k, (debut, fin) in enumerate(bornes)
    )

    print(
        f"{n} verbatims -> {N_SHARDS} shards : {repartition}",
        flush=True,
    )

    debut_modele = time.time()
    procs = []
    threads = []

    for k in range(N_SHARDS):
        env = os.environ.copy()

        # Le worker k ne voit qu'un seul GPU physique.
        env["CUDA_VISIBLE_DEVICES"] = gpus[k]

        env["SHARD_ID"] = str(k)
        env["N_SHARDS"] = str(N_SHARDS)

        env["ACTIVE_MODEL_ID"] = model_id
        env["ACTIVE_MODEL_SLUG"] = model_slug
        env["ACTIVE_OUTPUT_PATH"] = output_path
        env["ACTIVE_MULTIMODAL"] = "1" if multimodal else "0"
        env["ACTIVE_MAX_NUM_SEQS"] = str(max_num_seqs)
        env["ACTIVE_GPU_MEM_UTIL"] = str(gpu_mem_util)

        env["INPUT_PATH"] = INPUT_PATH
        env["BASE_OUTPUT_PATH"] = BASE_OUTPUT_PATH
        env["LIMIT"] = str(LIMIT)

        env["GPU_MEM_UTIL"] = str(GPU_MEM_UTIL)
        env["MAX_MODEL_LEN"] = str(MAX_MODEL_LEN)
        env["MAX_NEW_TOKENS"] = str(MAX_NEW_TOKENS)
        env["MAX_CHARS"] = str(MAX_CHARS)
        env["SEUIL_PARSING"] = str(SEUIL_PARSING)

        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.Popen(
            [sys.executable, SCRIPT_PATH],
            cwd=SCRIPT_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )

        procs.append(proc)

        thread = threading.Thread(
            target=_relais_sortie,
            args=(
                proc,
                f"[{model_slug} | shard {k}]",
                log_path_for_model(model_slug, k),
            ),
            daemon=True,
        )

        thread.start()
        threads.append(thread)

    codes_retour = []

    try:
        for proc in procs:
            codes_retour.append(
                proc.wait()
            )

    except KeyboardInterrupt:
        print(
            "Interruption manuelle : arrêt des workers.",
            flush=True,
        )

        for proc in procs:
            if proc.poll() is None:
                proc.terminate()

        for proc in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

        raise

    finally:
        for thread in threads:
            thread.join(timeout=10)

    duree = time.time() - debut_modele

    echecs = [
        k
        for k, code in enumerate(codes_retour)
        if code != 0
    ]

    if echecs:
        print(
            f"\nÉchec du modèle {model_id} après {duree_lisible(duree)}. "
            f"Shards concernés : {echecs}. "
            f"Codes de retour : {codes_retour}.",
            flush=True,
        )

        for k in echecs:
            print(
                f"Journal du shard {k} : "
                f"{log_path_for_model(model_slug, k)}",
                flush=True,
            )

        print(
            "Les shards partiels sont conservés pour inspection ; ils seront "
            "effacés au prochain lancement de ce modèle.",
            flush=True,
        )

        return False, duree

    fusionner(
        output_path
    )

    print(
        f"\nModèle terminé avec succès en {duree_lisible(duree)} : {model_id}",
        flush=True,
    )

    return True, duree


def run_orchestrateur():
    """
    Exécute tous les modèles l'un après l'autre.

    Un modèle doit être entièrement terminé et ses quatre workers doivent
    être fermés avant le chargement du modèle suivant.
    """
    if LIMIT:
        print(
            "\n" + "*" * 80
            + f"\nMODE TEST : seulement {LIMIT} verbatims traités."
            + f"\nSorties suffixées : {BASE_OUTPUT}"
            + "\nPour la campagne complète : LIMIT=0"
            + "\n" + "*" * 80,
            flush=True,
        )
    else:
        print(
            "\n" + "*" * 80
            + "\nCAMPAGNE COMPLÈTE (LIMIT=0)."
            + f"\nSorties : {BASE_OUTPUT}"
            + "\n" + "*" * 80,
            flush=True,
        )

    preflight(MODELS)

    total = len(MODELS)
    resultats = []
    debut_total = time.time()

    try:
        for numero, model in enumerate(MODELS, start=1):
            try:
                succes, duree = run_one_model(
                    model=model,
                    numero=numero,
                    total=total,
                )

            except KeyboardInterrupt:
                raise

            except Exception as exc:
                succes, duree = False, 0.0

                print(
                    f"\nErreur générale pour {model['id']} : "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

            resultats.append(
                {
                    "model_id": model["id"],
                    "model_slug": model["slug"],
                    "success": succes,
                    "duree": duree_lisible(duree),
                    "output_path": output_path_for_model(
                        model["slug"]
                    ),
                    "log_path": log_path_for_model(
                        model["slug"], 0
                    ),
                }
            )

            if not succes and not CONTINUE_ON_ERROR:
                print(
                    "\nArrêt demandé après le premier modèle en échec.",
                    flush=True,
                )
                break

            # Les processus workers sont maintenant fermés.
            # Leur mémoire GPU a donc été libérée avant le modèle suivant.

    except KeyboardInterrupt:
        print(
            "\nInterruption manuelle : le récapitulatif porte sur les modèles "
            "déjà traités.",
            flush=True,
        )

    finally:
        # Le récapitulatif est écrit même en cas d'interruption : c'est lui qui
        # dit quoi relancer le lendemain matin.
        ecrire_rapport(resultats, time.time() - debut_total)


def ecrire_rapport(resultats, duree_totale):
    if not resultats:
        print("Aucun modèle traité : pas de rapport.", flush=True)
        return

    rapport = pd.DataFrame(resultats)
    racine, _ = os.path.splitext(BASE_OUTPUT)
    rapport_path = f"{racine}__rapport_modeles.csv"
    rapport.to_csv(
        rapport_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(
        "\n"
        + "=" * 80
        + "\nRÉCAPITULATIF\n"
        + "=" * 80,
        flush=True,
    )
    print(
        rapport.to_string(index=False),
        flush=True,
    )
    print(
        f"\nDurée totale : {duree_lisible(duree_totale)}",
        flush=True,
    )
    print(
        f"Rapport enregistré : {rapport_path}",
        flush=True,
    )

    # La condition sur le nombre de résultats évite d'annoncer un test
    # concluant après une interruption : les modèles non tentés ne figurent
    # tout simplement pas dans le rapport.
    complet = len(resultats) == len(MODELS)
    if LIMIT and complet and all(r["success"] for r in resultats):
        print(
            f"\nTest de fumée concluant sur les {len(MODELS)} modèles.\n"
            "Lance la campagne complète avec :\n"
            "    LIMIT=0 python JDMA_couts_multimodel.py",
            flush=True,
        )
    elif LIMIT:
        manquants = [
            r["model_slug"]
            for r in resultats
            if not r["success"]
        ]
        if manquants or not complet:
            print(
                "\nTest de fumée incomplet : ne lance pas la campagne "
                "complète avant d'avoir corrigé "
                f"{manquants or 'les modèles non testés'}.",
                flush=True,
            )


def fusionner(output_path):
    """
    Fusionne les shards du modèle actuellement terminé.
    """
    morceaux = []
    for k in range(N_SHARDS):
        chemin = chemin_shard(
            k,
            output_path,
        )
        if not os.path.exists(chemin):
            raise RuntimeError(
                f"Fichier de shard manquant : {chemin}"
            )
        morceaux.append(
            pd.read_csv(chemin)
        )
    df = pd.concat(
        morceaux,
        ignore_index=True,
    )

    manquantes = [
        tache["dim"]
        for tache in TACHES
        if tache["dim"] not in df.columns
    ]
    if manquantes:
        raise RuntimeError(
            f"Dimensions absentes des shards fusionnés : {manquantes}"
        )

    if "_ordre" in df.columns:
        df = (
            df
            .sort_values("_ordre")
            .drop(columns=["_ordre"])
            .reset_index(drop=True)
        )
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(
        f"\nFusion : {len(df)} lignes -> {output_path}",
        flush=True,
    )
    for tache in TACHES:
        dim = tache["dim"]
        if dim in df.columns:
            n_codes = df[dim].notna().sum()
            print(
                f"  {dim} : {n_codes}/{len(df)} codés",
                flush=True,
            )
            distribution = (
                df[dim]
                .value_counts(dropna=False)
                .sort_index()
            )
            print(
                distribution.to_string(),
                flush=True,
            )
    if not KEEP_SHARDS:
        nettoyer_shards(output_path)
        print(
            "Fichiers de shards supprimés après fusion.",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 9. POINT D'ENTRÉE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if SHARD_ID is None:
        run_orchestrateur()
    else:
        run_worker(
            int(SHARD_ID)
        )
