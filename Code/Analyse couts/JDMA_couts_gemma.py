"""
Codage des trois coûts administratifs de Moynihan (learning, compliance,
psychological) sur les verbatims JDMA — VERSION GEMMA SEUL, POUR LE SERVEUR GPU
DE LA FACULTÉ (accès en SSH).

Dérivé de JDMA_couts_multimodel.py. Ce qui NE change pas, volontairement :
les trois prompts, les exemples-ancres, le gabarit de conversation
(build_conversation), le parsing et le décodage greedy. Autrement dit : à
corpus identique et à découpage en blocs près (voir point 5 ci-dessous), ce
script doit produire les mêmes codes que JDMA_couts_10000__gemma4_26b_a4b.csv.
Toute divergence sur le MÊME corpus signale un problème d'environnement
(version de vLLM, poids différents), pas un changement de méthode — c'est
précisément pour cela que rien du protocole (prompts, gabarit, parsing) n'a
été touché.

Ce qui change :
  1. MODELS ne contient plus que gemma-4-26B-A4B-it. Les trois autres modèles
     (Mistral, Qwen, EuroLLM) sont retirés, ainsi que les béquilles qui leur
     étaient propres (tokenizer_mode='mistral', contrôle de HF_TOKEN...).
  2. SKIP_EXISTING vaut 0 par défaut. Dans la version multimodèle il valait 1
     pour ne pas recoder un modèle déjà traité ; ici, comme il n'y a qu'un seul
     modèle et que le but est justement de le (re)coder sur le serveur, un 1
     par défaut aurait pour seul effet de faire échouer silencieusement la
     campagne si un ancien CSV traînait dans le dossier.
  3. Un contrôle du nombre de GPU réellement visibles est ajouté au préflight :
     sur une machine partagée, on ne lance pas 4 workers si un collègue occupe
     déjà deux cartes.
  4. TAILLE_MEMOIRE_MIN_GO : le préflight refuse de démarrer si un GPU n'a pas
     assez de mémoire libre, plutôt que de découvrir l'OOM après le
     téléchargement des poids.
  5. CORPUS COMPLET (160 962 lignes) au lieu de l'échantillon à 10 000, et
     traitement PAR BLOCS avec REPRISE :
       - INPUT_PATH pointe par défaut sur verbatims.csv (les 160 962
         expériences dédupliquées, colonnes id_experience / description),
         plutôt que sur l'échantillon JDMA_emotions_echantillon_10000.csv
         (colonnes ID expérience / Description). Les noms de colonnes
         diffèrent entre les deux fichiers ; ID_COL et TEXT_COL sont donc
         devenus configurables par variable d'environnement (voir §1).
       - Chaque shard ne soumet plus toute sa tranche d'un coup à vLLM : il
         la découpe en blocs de BLOCK_SIZE verbatims (4000 par défaut) et
         sauvegarde le shard sur disque après CHAQUE bloc, pas seulement après
         chaque dimension entière. Sur 160 962 lignes / 4 GPU / 3 dimensions,
         une dimension complète peut prendre largement plus d'une heure ; sans
         ce découpage, un plantage à la 3e heure (OOM passager, coupure
         réseau pendant un téléchargement, kill du serveur) fait tout
         reperdre pour le shard en cours.
       - Au démarrage, chaque worker relit le shard qu'il a éventuellement
         déjà écrit (voir charger_shard_existant) : les lignes déjà codées
         avec succès sont conservées telles quelles, seules les lignes
         manquantes ou dont le parsing avait échoué sont soumises à nouveau.
         Une relance après incident coûte donc au pire la durée d'un bloc, pas
         toute la campagne. Cette reprise se désactive avec RESUME=0.
       - Conséquence honnête : la composition exacte des batches soumis à
         vLLM change (blocs de 4000 au lieu d'un seul envoi de ~40 000). Le
         décodage restant greedy et déterministe par requête, cela ne devrait
         rien changer aux codes produits, mais ce n'est plus, au sens strict,
         un rejeu bit-à-bit du même envoi réseau qu'avant — à corpus
         identique la reproduction visée est celle des CODES, pas de l'ordre
         d'appel à vLLM.
       - Le contrôle de qualité (SEUIL_PARSING) est désormais aussi vérifié
         APRÈS CHAQUE BLOC, sur le taux cumulé depuis le début de la
         dimension, dès que SEUIL_PARSING_MIN_N verbatims (2000 par défaut)
         ont été tentés. Avant, un modèle qui décroche (gabarit refusé,
         génération qui part en boucle) n'était détecté qu'à la toute fin
         d'une dimension, potentiellement après plus d'une heure de calcul
         perdu sur le corpus complet.

MACHINE CIBLE : proliant-4h100
------------------------------
Diagnostic du 18/08/2026 :

    4 × NVIDIA H100 NVL, 95 830 Mio chacune, ~0 Mio occupés
    128 cœurs, 754 Go de RAM, aucun ordonnanceur (ni SLURM ni PBS)

« 4 clusters en SSH » se ramène donc au cas standard : UNE machine qui expose
quatre cartes. Le script lance quatre processus, un par carte
(CUDA_VISIBLE_DEVICES=k). Il n'y a aucun SSH dans le code : le SSH sert
uniquement à t'amener sur la machine.

Conséquence pratique de ces 94 Go par carte : gemma-4-26B-A4B en bf16 pèse
environ 52 Go, il reste donc ~30 Go de cache KV par GPU. C'est confortable, et
c'est pourquoi MAX_MODEL_LEN passe de 8192 à 4096 (nos verbatims plafonnent à
8000 caractères, soit ~2500 tokens, prompt système compris on reste très en
dessous de 4096) : moins de mémoire par séquence, donc plus de séquences
simultanées, donc un débit supérieur. C'est un réglage de performance, il
n'affecte pas les codages tant qu'aucun prompt n'est tronqué — le script
compte et signale les prompts trop longs le cas échéant.

Machine partagée : avant de lancer, vérifie que les cartes sont bien libres.

    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv

Si un collègue occupe deux cartes, lance sur les deux autres :

    N_SHARDS=2 GPU_IDS=2,3 LIMIT=0 python JDMA_couts_gemma.py

Le découpage s'adapte automatiquement : 2 shards de 5000 au lieu de 4 de 2500.

SURVIVRE À LA DÉCONNEXION SSH
-----------------------------
La campagne complète dure plusieurs heures. Lancée directement dans le terminal
SSH, elle meurt avec la connexion (Wi-Fi qui saute, Mac qui se met en veille).
Lance-la TOUJOURS sous tmux :

    tmux new -s couts
    LIMIT=40 python JDMA_couts_gemma.py     # test de fumée, ~20 min
    LIMIT=0  python JDMA_couts_gemma.py     # campagne complète
    # Ctrl-b puis d  pour détacher ; tmux attach -t couts pour revenir

Le script run_gemma_fac.sh fait cela pour toi.

MODE TEST
---------
LIMIT=40 ne traite que les 40 premiers verbatims mais charge réellement le
modèle : c'est le test qui révèle en vingt minutes les erreurs de chargement
(argument vLLM déprécié, OOM, gabarit de conversation refusé) au lieu de les
découvrir à 3 h du matin. Les sorties sont alors suffixées (_test40) pour
qu'un test ne puisse jamais être pris pour la campagne.

DEUX MODES D'EXÉCUTION, choisis selon SHARD_ID :

  * SHARD_ID absent  -> ORCHESTRATEUR : decoupe le CSV en N_SHARDS tranches
        contiguës (10000 / 4 = 2500), relance ce meme fichier en sous-processus
        avec CUDA_VISIBLE_DEVICES=k, puis fusionne les sorties partielles.
  * SHARD_ID = k     -> WORKER : ne voit qu'un GPU, charge le modele dessus et
        ne traite que la tranche k.

MOTEUR D'INFERENCE
------------------
vLLM avec batching continu : les verbatims d'un shard sont soumis en une seule
fois et vLLM les regroupe dynamiquement en batches sur le GPU. Decodage greedy
(temperature=0) : les sorties restent deterministes.

ATTENTION : le gabarit de conversation (build_conversation) diffère de celui de
JDMA_couts_V1.py. Les codages produits par V1 (JDMA_couts_10000.csv) ne sont
donc PAS comparables directement à ceux produits ici.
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
# Un seul modèle ici. La structure en liste est conservée telle quelle : elle
# ne coûte rien, et le jour où tu voudras ajouter un modèle de contrôle sur ce
# serveur, il suffira d'ajouter une entrée sans toucher au reste du code.
#
# Les quatre GPU travaillent en parallèle : une instance indépendante du modèle
# par GPU (data parallélisme). Ce n'est PAS du tensor parallélisme — le modèle
# tient entièrement sur une carte, donc le découper serait une perte sèche en
# communication inter-GPU.
#
# Clés reconnues pour chaque modèle :
#
#   "multimodal"    : le modèle accepte des images ou des vidéos. On peut alors
#                     demander à vLLM de ne réserver aucune place pour ces
#                     modalités (voir MM_LIMIT).
#   "max_num_seqs"  : plafond de séquences traitées simultanément. Absent =
#                     valeur par défaut de vLLM (1024).
#   "gpu_mem_util"  : surcharge de GPU_MEM_UTIL pour ce seul modèle.

MODELS = [
    {
        "id": "google/gemma-4-26B-A4B-it",
        "slug": "gemma4_26b_a4b",
        # Modèle vision-langage : vLLM charge aussi l'encodeur visuel, inutile
        # pour nous mais inoffensif. Ne PAS tenter de l'économiser avec
        # limit_mm_per_prompt (voir MM_LIMIT plus bas, et l'AttributeError
        # documentée qui en découle sur cette architecture).
        "multimodal": True,
        # Sur H100 NVL 94 Go, avec MAX_MODEL_LEN=4096, le cache KV disponible
        # supporte largement 1024 séquences simultanées (défaut vLLM).
        # On laisse donc vLLM décider.
    },
]
# Corpus complet (160 962 expériences dédupliquées, une ligne par
# id_experience). Copie ce fichier depuis Code/data/processed/verbatims.csv
# À CÔTÉ de ce script sur le serveur avant de lancer (voir preflight, qui
# vérifie sa présence et ses colonnes avant tout chargement de modèle).
#
# Pour revenir à l'échantillon de validation à 10 000 lignes :
#   INPUT_PATH=JDMA_emotions_echantillon_10000.csv \
#   ID_COL="ID expérience" TEXT_COL=Description LIMIT=0 python JDMA_couts_gemma.py
INPUT_PATH = os.environ.get(
    "INPUT_PATH",
    "verbatims.csv",
)

# Noms de colonnes rendus configurables car ils diffèrent entre les deux
# corpus : verbatims.csv (extraction complète) utilise des noms en minuscules
# sans accent (id_experience, description) ; l'échantillon de validation
# JDMA_emotions_echantillon_10000.csv utilise "ID expérience" / "Description".
# Se tromper de nom ici échouerait tout de suite, au préflight (colonne
# absente), jamais silencieusement.
ID_COL = os.environ.get("ID_COL", "id_experience")
TEXT_COL = os.environ.get("TEXT_COL", "description")

# Le programme ajoutera automatiquement le nom du modèle :
#
# JDMA_couts_160962__gemma4_26b_a4b.csv
#
# Nom distinct de la campagne à 10 000 (JDMA_couts_10000__gemma4_26b_a4b.csv,
# lue par rapport_couts_multimodel.qmd et couts_emotions.qmd) : les deux
# corpus étant différents, écraser l'un avec l'autre sous le même nom aurait
# cassé ces rapports sans avertissement. Pour comparer malgré tout deux
# campagnes sur le corpus complet (par ex. avant/après une modification de
# prompt), change le nom au lancement :
#
#   BASE_OUTPUT_PATH=JDMA_couts_160962_v2.csv LIMIT=0 python JDMA_couts_gemma.py
BASE_OUTPUT_PATH = os.environ.get(
    "BASE_OUTPUT_PATH",
    "JDMA_couts_160962.csv",
)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "96"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "8000"))

# Taille des blocs traités et sauvegardés en une fois, par shard et par
# dimension. Sur 160 962 lignes / 4 shards, un shard porte ~40 000 verbatims :
# à 4000 par bloc, une dimension avance et s'écrit sur disque en ~10 étapes
# au lieu d'une seule. Plus petit = reprise plus fine mais plus d'écritures
# CSV (chacune réécrit le shard entier, ~40 000 lignes : négligeable en temps,
# mais inutile de descendre très bas).
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", "4000"))

# Nombre minimal de verbatims tentés, DEPUIS LE DÉBUT DE LA DIMENSION EN
# COURS, avant que le contrôle de qualité (SEUIL_PARSING) puisse interrompre
# la campagne. Sans ce plancher, un premier bloc anormalement bruité (petit
# échantillon, donc taux instable) déclencherait un abandon sur du bruit
# statistique plutôt que sur un vrai décrochage du modèle.
SEUIL_PARSING_MIN_N = int(os.environ.get("SEUIL_PARSING_MIN_N", "2000"))

# Reprendre un shard déjà partiellement écrit par une exécution précédente
# (voir charger_shard_existant) plutôt que de tout recoder. Les lignes déjà
# codées avec succès sont conservées ; celles manquantes ou dont le parsing
# avait échoué sont retentées. RESUME=0 force un shard neuf (comportement de
# nettoyer_shards ci-dessous, comme dans la version d'origine).
RESUME = os.environ.get(
    "RESUME",
    "1",
).lower() in {"1", "true", "yes", "oui"}

# Un worker par GPU. proliant-4h100 en expose quatre.
N_SHARDS = int(os.environ.get("N_SHARDS", "4"))
GPU_MEM_UTIL = float(os.environ.get("GPU_MEM_UTIL", "0.90"))

# 4096 au lieu de 8192. Ce n'est pas un pari, c'est une borne :
#
#   les textes sont tronqués à MAX_CHARS = 8000 caractères (run_worker) ;
#   en comptant très prudemment 1 token pour 3 caractères -> 2667 tokens ;
#   + TOKENS_SYSTEME = 800 (prompt système, exemples-ancres, gabarit) ;
#   + MAX_NEW_TOKENS = 96 de génération ;
#   = 3563 tokens au grand maximum, soit 533 de marge sous 4096.
#
# Le ratio réel du français est plutôt de 3,5 à 4 caractères par token : la
# marge effective est donc bien plus large. Diviser le contexte par deux
# double le nombre de séquences que le cache KV peut héberger, donc le débit.
# Le préflight recalcule néanmoins cette borne sur le corpus réel et avertit
# si elle est franchie : un prompt tronqué produirait un codage qui semble
# valide mais ne porte que sur le début du verbatim — l'erreur invisible par
# excellence, indétectable dans les résultats agrégés.
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))

# Marge de sécurité de l'estimation ci-dessus : nombre de tokens réservés au
# prompt système, aux exemples-ancres et au gabarit de conversation.
TOKENS_SYSTEME = int(os.environ.get("TOKENS_SYSTEME", "800"))

# Mémoire libre minimale exigée par GPU, en gigaoctets. gemma-4-26B-A4B pèse
# ~52 Go en bf16 ; on exige 70 Go pour garantir un cache KV utilisable.
# Sur H100 NVL (94 Go) une carte libre passe largement ; une carte déjà
# occupée par un autre utilisateur est écartée AVANT le téléchargement des
# poids, au lieu de faire échouer le worker vingt minutes plus tard.
MEMOIRE_MIN_GO = float(os.environ.get("MEMOIRE_MIN_GO", "70"))

# Exemple :
# GPU_IDS="0,1,2,3"
GPU_IDS = os.environ.get("GPU_IDS", "")

# Nombre de verbatims traités. 0 = tout le fichier.
# 40 = test de fumée : chaque modèle est chargé, presque rien n'est codé.
LIMIT = int(os.environ.get("LIMIT", "0"))

# Si le fichier final d'un modèle existe déjà, le modèle est ignoré.
#
# Défaut inversé par rapport à la version multimodèle (0 au lieu de 1). Là-bas,
# ce garde-fou évitait de recoder trois modèles déjà traités quand le quatrième
# avait échoué. Ici il n'y a qu'un modèle, et le but explicite est de le coder
# sur ce serveur : si un ancien JDMA_couts_10000__gemma4_26b_a4b.csv a été
# copié dans le dossier, SKIP_EXISTING=1 ferait « réussir » la campagne en
# zéro seconde sans rien calculer. Le script avertit avant d'écraser.
SKIP_EXISTING = os.environ.get(
    "SKIP_EXISTING",
    "0",
).lower() in {"1", "true", "yes", "oui"}

# Si un modèle échoue, passer malgré tout au modèle suivant.
# Sans objet avec un seul modèle, conservé pour la compatibilité du code.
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
        JDMA_couts_10000__gemma4_26b_a4b.csv

    (ou JDMA_couts_10000_test40__gemma4_26b_a4b.csv en mode test)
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


def charger_shard_existant(chemin, df_reference):
    """
    Relit un shard laissé par une exécution précédente et vérifie qu'il
    correspond bien À CE shard-ci (même corpus, même découpage), avant de
    s'en servir pour la reprise.

    On compare la colonne ID_COL, ligne à ligne et dans l'ordre, plutôt que la
    seule longueur : un changement de N_SHARDS, de GPU_IDS ou de LIMIT entre
    deux lancements déplace les bornes des shards, et un shard qui a la bonne
    taille par coïncidence mais pas les mêmes lignes donnerait une reprise
    silencieusement fausse (des codes recopiés en face du mauvais verbatim).
    id_experience est unique sur tout le corpus (vérifié à la construction de
    verbatims.csv), la comparaison est donc sans ambiguïté.

    Renvoie le DataFrame existant si compatible, sinon None (avec un message
    expliquant pourquoi) : dans les deux cas, l'appelant peut continuer sans
    condition particulière.
    """
    if not os.path.exists(chemin):
        return None
    try:
        df_existant = pd.read_csv(chemin)
    except Exception as exc:
        print(
            f"Shard existant illisible ({chemin}, "
            f"{type(exc).__name__}: {exc}) : reprise ignorée, on repart de "
            "zéro pour ce shard.",
            flush=True,
        )
        return None

    if len(df_existant) != len(df_reference) or ID_COL not in df_existant.columns:
        print(
            f"Shard existant incompatible ({chemin} : {len(df_existant)} "
            f"lignes, {len(df_reference)} attendues) : reprise ignorée, on "
            "repart de zéro pour ce shard. Cause probable : N_SHARDS, "
            "GPU_IDS ou LIMIT différents du lancement précédent.",
            flush=True,
        )
        return None

    if not df_existant[ID_COL].reset_index(drop=True).equals(
        df_reference[ID_COL].reset_index(drop=True)
    ):
        print(
            f"Shard existant incompatible ({chemin} : identifiants "
            "différents de la tranche attendue) : reprise ignorée, on "
            "repart de zéro pour ce shard.",
            flush=True,
        )
        return None

    return df_existant


def charger_corpus():
    """Lecture commune orchestrateur / worker, pour que le decoupage soit
    calcule exactement de la meme facon des deux cotes.

    Seules ID_COL et TEXT_COL sont chargées : verbatims.csv porte aussi
    date_publication et jusqu'à trois ID de structure qui ne servent pas ici.
    Les ignorer garde le CSV de sortie au format voulu (identifiant + texte +
    3 coûts) sans colonnes parasites, et allège la lecture sur 160 962 lignes.
    """
    df = pd.read_csv(INPUT_PATH, usecols=[ID_COL, TEXT_COL])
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
    """
    Liste ordonnée de jeux d'arguments, du plus complet au plus neutre.

    Les variantes propres à Mistral (tokenizer_mode / config_format /
    load_format = 'mistral') ont été retirées : elles n'ont aucun effet sur un
    dépôt google/. Ne subsiste que la dégradation multimodale, désactivée par
    défaut (voir MM_LIMIT).
    """
    if multimodal and MM_LIMIT:
        variantes_mm = [
            {"image": 0, "video": 0},
            {"image": 0},
            None,
        ]
    else:
        variantes_mm = [None]

    variantes = []
    for mm in variantes_mm:
        kwargs = dict(base)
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

    chemin_shard_actuel = chemin_shard(shard_id, ACTIVE_OUTPUT_PATH)

    # Reprise : si ce shard a déjà été (partiellement) écrit par une
    # exécution précédente et que RESUME=1, on récupère les codes déjà
    # obtenus. Un dim absent de df_existant (dimension jamais atteinte avant
    # l'incident) est simplement initialisé à vide, comme pour un shard neuf.
    df_existant = (
        charger_shard_existant(chemin_shard_actuel, df)
        if RESUME
        else None
    )
    for tache in TACHES:
        dim = tache["dim"]
        if df_existant is not None and dim in df_existant.columns:
            df[dim] = df_existant[dim].values
        else:
            df[dim] = None
    if df_existant is not None:
        n_recuperes = sum(
            int(df[tache["dim"]].notna().sum()) for tache in TACHES
        )
        print(
            f"Reprise : shard existant chargé ({chemin_shard_actuel}), "
            f"{n_recuperes} codes déjà présents sur "
            f"{len(df) * len(TACHES)} au total (les lignes déjà codées ne "
            "seront pas retraitées).",
            flush=True,
        )

    # Une seule barre de progression : quatre workers affichant leur barre en
    # même temps rendent la console et les journaux illisibles.
    afficher_progression = shard_id == 0

    for numero_dimension, tache in enumerate(TACHES, start=1):
        dim = tache["dim"]
        debut_dim = time.time()

        # codes[i] vaut déjà un entier pour les lignes récupérées de la
        # reprise (ou None si jamais traitées, ou si le parsing avait
        # échoué la fois précédente — auquel cas elles sont retentées ici,
        # ce qui est le comportement voulu : un échec de parsing n'est pas
        # un résultat définitif).
        codes = [
            (int(v) if pd.notna(v) else None)
            for v in df[dim]
        ]
        a_traiter = [i for i in idx_pleins if codes[i] is None]
        n_deja = len(idx_pleins) - len(a_traiter)

        print(
            f"\nDimension {numero_dimension}/{len(TACHES)} : {dim}"
            + (
                f" — {n_deja}/{len(idx_pleins)} déjà codés, "
                f"{len(a_traiter)} restants"
                if n_deja
                else f" — {len(a_traiter)} textes à soumettre à vLLM"
            ),
            flush=True,
        )

        exemples_echecs = []
        n_ok_cumule = n_deja
        n_traites_cumule = n_deja

        for depart in range(0, len(a_traiter), BLOCK_SIZE):
            bloc = a_traiter[depart:depart + BLOCK_SIZE]
            conversations = [
                build_conversation(tache, textes[i])
                for i in bloc
            ]
            outputs = chat_batch(
                llm,
                conversations,
                sampling_params,
                use_tqdm=afficher_progression,
            )
            n_ok_bloc = 0
            for i, out in zip(bloc, outputs):
                try:
                    reply = out.outputs[0].text
                    code = parse_reply(reply, dim)
                except Exception as exc:
                    code = None
                    numero_ligne = debut + i + 1
                    print(
                        f"Ligne {numero_ligne} : "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    reply = ""
                codes[i] = code
                if code is not None:
                    n_ok_bloc += 1
                elif len(exemples_echecs) < 3:
                    exemples_echecs.append(reply[:200])

            n_ok_cumule += n_ok_bloc
            n_traites_cumule += len(bloc)
            taux_cumule = (
                n_ok_cumule / n_traites_cumule
                if n_traites_cumule
                else 1.0
            )

            # Sauvegarde après CHAQUE bloc, pas seulement en fin de
            # dimension : c'est ce qui borne la perte en cas d'incident à la
            # durée d'un bloc plutôt qu'à celle de la dimension entière.
            df[dim] = codes
            df.to_csv(
                chemin_shard_actuel,
                index=False,
                encoding="utf-8-sig",
            )

            print(
                f"  bloc {depart}-{depart + len(bloc)} : "
                f"{n_ok_bloc}/{len(bloc)} codés "
                f"(cumulé {n_ok_cumule}/{n_traites_cumule} = "
                f"{taux_cumule:.1%})",
                flush=True,
            )

            # Contrôle qualité anticipé : inutile d'attendre la fin de la
            # dimension (potentiellement > 1 h sur le corpus complet) pour
            # détecter un modèle qui décroche. Le plancher SEUIL_PARSING_MIN_N
            # évite de réagir au bruit d'un tout petit premier bloc.
            if (
                n_traites_cumule >= SEUIL_PARSING_MIN_N
                and taux_cumule < SEUIL_PARSING
            ):
                for exemple in exemples_echecs:
                    print(
                        f"Sortie non parsée (extrait) : {exemple!r}",
                        flush=True,
                    )
                raise RuntimeError(
                    f"Trop de sorties invalides pour {ACTIVE_MODEL_ID}, "
                    f"dimension {dim} : {n_ok_cumule}/{n_traites_cumule} "
                    f"({taux_cumule:.1%}, seuil {SEUIL_PARSING:.0%}) après "
                    f"{n_traites_cumule} verbatims. Abandon anticipé, avant "
                    "la fin de la dimension : voir "
                    f"{chemin_shard_actuel} pour les codes déjà obtenus."
                )

        n_ok = n_ok_cumule
        n_attendus = len(idx_pleins)
        n_echecs = n_attendus - n_ok
        taux_reussite = n_ok / n_attendus if n_attendus else 1.0

        print(
            f"{dim} : {n_ok}/{n_attendus} codés "
            f"({taux_reussite:.1%}, {n_echecs} échecs de parsing) "
            f"en {duree_lisible(time.time() - debut_dim)}",
            flush=True,
        )

        # Filet de sécurité : si le seuil n'a jamais été franchi bloc par
        # bloc (par ex. beaucoup de lignes déjà valides via la reprise, puis
        # une queue de blocs ratés trop petite individuellement pour
        # déclencher le contrôle anticipé) mais que le taux global de la
        # dimension reste sous le seuil, on s'arrête quand même ici.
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
def inventaire_gpu():
    """
    Interroge nvidia-smi et renvoie [(index, nom, total_Mio, libre_Mio), ...].

    On passe par nvidia-smi plutôt que par torch.cuda : l'orchestrateur ne doit
    surtout pas initialiser CUDA dans son propre processus, sinon les workers
    héritent d'un contexte CUDA déjà ouvert et le placement par
    CUDA_VISIBLE_DEVICES devient imprévisible.

    Renvoie None si nvidia-smi est introuvable ou illisible : on avertit alors
    sans bloquer, le diagnostic ne doit pas empêcher une campagne par ailleurs
    correcte.
    """
    try:
        sortie = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    cartes = []
    for ligne in sortie.strip().splitlines():
        champs = [c.strip() for c in ligne.split(",")]
        if len(champs) != 4:
            continue
        try:
            cartes.append(
                (
                    int(champs[0]),
                    champs[1],
                    int(champs[2]),
                    int(champs[3]),
                )
            )
        except ValueError:
            continue
    return cartes or None


def controler_gpu():
    """
    Vérifie que les GPU demandés existent et sont assez libres.

    Machine partagée sans ordonnanceur : rien n'empêche un collègue d'occuper
    deux cartes pendant que tu lances quatre workers. Sans ce contrôle, deux
    workers téléchargeraient les poids, chargeraient le modèle, puis
    échoueraient en OOM — après une demi-heure perdue et, plus grave, en
    laissant deux shards manquants qui feraient échouer la fusion.
    """
    avertissements = []
    cartes = inventaire_gpu()

    if cartes is None:
        avertissements.append(
            "nvidia-smi introuvable ou illisible : impossible de vérifier les "
            "GPU. La campagne est lancée sans ce contrôle."
        )
        return avertissements

    print(
        f"\n{len(cartes)} GPU détectés :",
        flush=True,
    )
    for index, nom, total, libre in cartes:
        print(
            f"  GPU {index} : {nom}, "
            f"{libre / 1024:.0f} Go libres sur {total / 1024:.0f} Go",
            flush=True,
        )

    demandes = [
        gpu.strip()
        for gpu in GPU_IDS.split(",")
        if gpu.strip()
    ] or [str(k) for k in range(N_SHARDS)]

    connus = {str(index): (nom, total, libre) for index, nom, total, libre in cartes}

    introuvables = [g for g in demandes if g not in connus]
    if introuvables:
        raise SystemExit(
            f"GPU demandés mais absents de la machine : {introuvables}. "
            f"GPU disponibles : {sorted(connus)}. "
            "Ajuste N_SHARDS et GPU_IDS."
        )

    trop_occupes = [
        (g, connus[g][2] / 1024)
        for g in demandes
        if connus[g][2] / 1024 < MEMOIRE_MIN_GO
    ]
    if trop_occupes:
        detail = ", ".join(
            f"GPU {g} ({libre:.0f} Go libres)"
            for g, libre in trop_occupes
        )
        libres = [
            g
            for g in sorted(connus)
            if connus[g][2] / 1024 >= MEMOIRE_MIN_GO
        ]
        raise SystemExit(
            f"Mémoire insuffisante sur : {detail}. "
            f"Seuil exigé : {MEMOIRE_MIN_GO:.0f} Go "
            "(gemma-4-26B-A4B pèse ~52 Go en bf16, le reste sert de cache KV).\n"
            f"GPU actuellement utilisables : {libres or 'aucun'}.\n"
            "Relance en ciblant les cartes libres, par exemple :\n"
            f"    N_SHARDS={len(libres)} GPU_IDS={','.join(libres)} "
            "LIMIT=0 python JDMA_couts_gemma.py\n"
            "Ou abaisse le seuil si tu sais ce que tu fais : MEMOIRE_MIN_GO=60"
        )

    return avertissements


def controler_longueur_prompts():
    """
    Vérifie qu'aucun verbatim ne dépasse MAX_MODEL_LEN une fois le prompt
    système ajouté.

    Justification : MAX_MODEL_LEN a été abaissé de 8192 à 4096 pour gagner du
    débit. Si l'hypothèse est fausse pour quelques verbatims, vLLM tronque ou
    rejette la requête — et un verbatim tronqué reçoit un code qui a l'air
    valide mais ne porte que sur son début. C'est le genre d'erreur qu'on ne
    voit jamais dans les résultats agrégés. On la détecte donc ici.

    L'estimation reste prudente : on compte 1 token pour 3 caractères, ce qui
    surestime le français (plutôt 3,5 à 4 caractères par token). Un faux
    positif coûte un avertissement, un faux négatif coûte des codages faux.
    """
    avertissements = []

    textes = pd.read_csv(INPUT_PATH, usecols=[TEXT_COL])[TEXT_COL]
    longueurs = (
        textes.fillna("")
        .astype(str)
        .str.slice(0, MAX_CHARS)
        .str.len()
    )
    tokens_estimes = longueurs / 3 + TOKENS_SYSTEME
    budget = MAX_MODEL_LEN - MAX_NEW_TOKENS
    depassements = int((tokens_estimes > budget).sum())

    print(
        f"\nLongueur des prompts (estimation prudente, 1 token = 3 caractères) :"
        f"\n  verbatim le plus long : {int(longueurs.max())} caractères "
        f"-> ~{int(tokens_estimes.max())} tokens"
        f"\n  budget disponible     : {budget} tokens "
        f"(MAX_MODEL_LEN={MAX_MODEL_LEN} - MAX_NEW_TOKENS={MAX_NEW_TOKENS})",
        flush=True,
    )

    if depassements:
        avertissements.append(
            f"{depassements} verbatim(s) risquent de dépasser le budget de "
            f"{budget} tokens et seraient tronqués — leur codage porterait "
            "alors sur un texte incomplet. Relance avec un contexte plus "
            "large :\n    MAX_MODEL_LEN=8192 LIMIT=0 python JDMA_couts_gemma.py"
        )

    return avertissements


def preflight(models):
    """
    Contrôles faits une seule fois, avant tout chargement de modèle.
    Objectif : ne pas découvrir un paquet manquant après trois heures de calcul.

    Par rapport à la version multimodèle : les contrôles propres à Mistral
    (mistral_common, jeton Hugging Face pour un dépôt à conditions) sont
    retirés, et deux contrôles propres au serveur partagé sont ajoutés.
    """
    avertissements = []

    if not os.path.exists(INPUT_PATH):
        raise SystemExit(
            f"Fichier d'entrée introuvable : {INPUT_PATH}\n"
            f"Répertoire courant : {os.getcwd()}\n"
            "Vérifie que le CSV d'entrée a bien été copié sur le serveur, "
            "à côté de ce script."
        )

    colonnes = pd.read_csv(INPUT_PATH, nrows=1).columns
    colonnes_manquantes = [
        c for c in (ID_COL, TEXT_COL) if c not in colonnes
    ]
    if colonnes_manquantes:
        raise SystemExit(
            f"Colonne(s) {colonnes_manquantes} absente(s) de {INPUT_PATH}. "
            f"Colonnes disponibles : {list(colonnes)}\n"
            "ID_COL et TEXT_COL sont configurables par variable "
            "d'environnement si ce fichier n'utilise pas les noms de "
            "verbatims.csv (id_experience / description)."
        )

    try:
        import vllm  # noqa: F401
        print(
            f"vLLM version {getattr(vllm, '__version__', 'inconnue')}",
            flush=True,
        )
    except ImportError:
        raise SystemExit(
            "vLLM n'est pas installé dans cet environnement Python.\n"
            f"Interpréteur utilisé : {sys.executable}\n"
            "Sur le serveur, pense à activer le bon environnement conda "
            "avant de lancer le script."
        )

    avertissements += controler_gpu()
    avertissements += controler_longueur_prompts()

    for message in avertissements:
        print(f"\nAVERTISSEMENT : {message}", flush=True)

    return avertissements


def predownload(model):
    """
    Rapatrie les poids une seule fois, avant de lancer les quatre workers.

    Sans cela les quatre workers demandent simultanément le même dépôt : ils se
    bloquent mutuellement sur les verrous du cache Hugging Face et la
    progression du téléchargement est noyée dans quatre journaux entrelacés.

    Sur le serveur de la fac, c'est la première étape longue : ~52 Go à
    rapatrier. Si le cache Hugging Face est sur un disque à quota serré,
    déplace-le avant de lancer :
        export HF_HOME=/chemin/vers/un/disque/spacieux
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

    # Formats de poids inutiles pour vLLM : on évite de télécharger deux fois
    # le même modèle sous des conditionnements différents.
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

    if os.path.exists(output_path):
        if SKIP_EXISTING:
            print(
                f"Fichier final déjà présent : {output_path}\n"
                "Modèle ignoré (SKIP_EXISTING=1). "
                "Pour recoder malgré tout : SKIP_EXISTING=0",
                flush=True,
            )
            return True, 0.0

        # SKIP_EXISTING=0 par défaut ici : on écrase, mais jamais en silence.
        # Un codage LLM représente plusieurs heures de GPU ; l'écraser par
        # inadvertance et s'en apercevoir trois semaines plus tard, au moment
        # de recalculer un alpha de Krippendorff, coûte bien plus cher que
        # cet avertissement.
        print(
            f"\nATTENTION : {output_path} existe déjà et SERA ÉCRASÉ "
            "en fin de campagne.\n"
            "Pour conserver l'ancien codage et comparer les deux :\n"
            "    BASE_OUTPUT_PATH=JDMA_couts_10000_fac.csv "
            "LIMIT=0 python JDMA_couts_gemma.py",
            flush=True,
        )

    if RESUME:
        # On NE supprime PAS les shards existants : c'est justement ce qui
        # permet à chaque worker de reprendre où il s'était arrêté (voir
        # charger_shard_existant, appelé dans run_worker). Un shard
        # incompatible (autre découpage, autre corpus) est de toute façon
        # détecté et ignoré individuellement par le worker concerné, sans
        # intervention ici.
        print(
            "Reprise activée (RESUME=1) : les shards existants compatibles "
            "seront réutilisés. Pour repartir de zéro : RESUME=0.",
            flush=True,
        )
    else:
        # Shards laissés par une exécution précédente : on repart propre,
        # sinon ils s'accumulent et brouillent le diagnostic.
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
        env["TEXT_COL"] = TEXT_COL
        env["LIMIT"] = str(LIMIT)

        env["GPU_MEM_UTIL"] = str(GPU_MEM_UTIL)
        env["MAX_MODEL_LEN"] = str(MAX_MODEL_LEN)
        env["MAX_NEW_TOKENS"] = str(MAX_NEW_TOKENS)
        env["MAX_CHARS"] = str(MAX_CHARS)
        env["SEUIL_PARSING"] = str(SEUIL_PARSING)
        env["SEUIL_PARSING_MIN_N"] = str(SEUIL_PARSING_MIN_N)
        env["BLOCK_SIZE"] = str(BLOCK_SIZE)
        env["RESUME"] = "1" if RESUME else "0"
        env["ID_COL"] = ID_COL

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
    Exécute les modèles de MODELS l'un après l'autre — ici, Gemma seul.

    Un modèle doit être entièrement terminé et ses quatre workers doivent
    être fermés (donc leur mémoire GPU libérée) avant le chargement du suivant.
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
            "\nTest de fumée concluant.\n"
            "Lance la campagne complète, sous tmux, avec :\n"
            "    LIMIT=0 python JDMA_couts_gemma.py",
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
