"""
Codage des trois coûts administratifs de Moynihan (learning, compliance,
psychological) sur les verbatims JDMA, via Gemma.

Une dimension à la fois : un prompt spécifique par dimension, trois passes
successives sur le corpus. Sortie binaire 0/1 (absence / présence).
Codage MULTI-LABEL : les trois dimensions sont indépendantes, un verbatim
peut cumuler plusieurs coûts.

EXECUTION DATA-PARALLELE SUR 4 GPU
----------------------------------
Un seul clic (PyCharm : Run). Deux modes, choisis selon SHARD_ID :

  * SHARD_ID absent  -> ORCHESTRATEUR : decoupe le CSV en N_SHARDS tranches
        contiguës (10000 / 4 = 2500), relance ce meme fichier en sous-processus
        avec CUDA_VISIBLE_DEVICES=k, puis fusionne les sorties partielles.
  * SHARD_ID = k     -> WORKER : ne voit qu'un GPU, charge le modele dessus et
        ne traite que la tranche k.

MOTEUR D'INFERENCE
------------------
vLLM avec batching continu : les 2500 verbatims d'un shard sont soumis en une
seule fois et vLLM les regroupe dynamiquement en batches sur le GPU. C'est un a
deux ordres de grandeur plus rapide que la generation transformers verbatim par
verbatim. Decodage greedy (temperature=0) : les sorties restent deterministes.

ATTENTION : changer de moteur d'inference peut modifier a la marge les codages
par rapport a JDMA_couts_1000.csv (produit avec transformers). Si tu compares
les deux, revalide sur un sous-echantillon commun.
"""

import json
import os
import re
import subprocess
import sys
import threading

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
MODEL_ID       = "google/gemma-4-26B-A4B-it"
INPUT_PATH     = os.environ.get("INPUT_PATH",  "JDMA_emotions_echantillon_10000.csv")
OUTPUT_PATH    = os.environ.get("OUTPUT_PATH", "JDMA_couts_10000.csv")
TEXT_COL       = "Description"
MAX_NEW_TOKENS = 96
MAX_CHARS      = 8000

# Parallelisme
N_SHARDS       = int(os.environ.get("N_SHARDS", "4"))   # 1 shard = 1 GPU
GPU_MEM_UTIL   = float(os.environ.get("GPU_MEM_UTIL", "0.90"))
MAX_MODEL_LEN  = int(os.environ.get("MAX_MODEL_LEN", "8192"))
GPU_IDS        = os.environ.get("GPU_IDS", "")          # ex. "0,1,2,3" ; vide = 0..N-1
LIMIT          = int(os.environ.get("LIMIT", "0"))      # 0 = tout le fichier

# Rempli par l'orchestrateur ; None => on EST l'orchestrateur.
SHARD_ID       = os.environ.get("SHARD_ID")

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
    exemples = "\n".join(f"{t} --> {c}" for t, c in tache["exemples"])
    return [
        {"role": "system", "content": tache["system"] + "\n\nExemples :\n" + exemples},
        {"role": "user", "content":
            f'Texte à évaluer :\n"""{text}"""\n\n'
            "Réponds exactement dans ce format JSON :\n"
            f'{{"{tache["dim"]}": 0|1|2|3}}'},
    ]


def chat_batch(llm, conversations, sampling_params):
    """llm.chat() sur une liste de conversations, avec repli si le modele
    n'accepte pas chat_template_kwargs / enable_thinking."""
    try:
        return llm.chat(
            conversations,
            sampling_params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=True,
        )
    except (TypeError, ValueError):
        return llm.chat(conversations, sampling_params, use_tqdm=True)


# ---------------------------------------------------------------------------
# 4. DECOUPAGE EN SHARDS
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


def chemin_shard(k):
    racine, ext = os.path.splitext(OUTPUT_PATH)
    return f"{racine}.shard{k}{ext}"


def charger_corpus():
    """Lecture commune orchestrateur / worker, pour que le decoupage soit
    calcule exactement de la meme facon des deux cotes."""
    df = pd.read_csv(INPUT_PATH)
    if LIMIT:
        df = df.head(LIMIT).copy()
    return df


# ---------------------------------------------------------------------------
# 5. MODE WORKER — un seul GPU, une seule tranche
# ---------------------------------------------------------------------------
def run_worker(shard_id):
    # Import ici et pas en tete de fichier : vLLM initialise CUDA a l'import,
    # or CUDA_VISIBLE_DEVICES doit deja etre positionne. L'orchestrateur ne
    # doit jamais executer cet import.
    from vllm import LLM, SamplingParams

    df_total = charger_corpus()
    debut, fin = bornes_shards(len(df_total), N_SHARDS)[shard_id]
    df = df_total.iloc[debut:fin].copy()
    df["_ordre"] = range(debut, fin)      # position d'origine, pour la fusion

    print(f"shard {shard_id} : lignes {debut}..{fin - 1} ({len(df)} verbatims) "
          f"sur GPU physique {os.environ.get('CUDA_VISIBLE_DEVICES', '?')}", flush=True)

    llm = LLM(
        model=MODEL_ID,
        tensor_parallel_size=1,        # 1 GPU par shard : aucune comm inter-GPU
        dtype="bfloat16",
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=0.0,        # equivalent de do_sample=False
        top_p=1.0,
        max_tokens=MAX_NEW_TOKENS,
    )

    textes = [("" if pd.isna(t) else str(t))[:MAX_CHARS] for t in df[TEXT_COL]]

    for tache in TACHES:
        dim = tache["dim"]
        print(f"--- {dim} ---", flush=True)

        # On n'envoie au modele que les textes non vides ; on garde leur position.
        idx_pleins = [i for i, t in enumerate(textes) if t.strip()]
        conversations = [build_conversation(tache, textes[i]) for i in idx_pleins]
        print(f"{len(conversations)} textes soumis en batch continu", flush=True)

        codes = [None] * len(textes)
        if conversations:
            outputs = chat_batch(llm, conversations, sampling_params)
            for i, out in zip(idx_pleins, outputs):
                try:
                    codes[i] = parse_reply(out.outputs[0].text, dim)
                except Exception as e:
                    print(f"ligne {debut + i + 1} : {type(e).__name__}: {e}", flush=True)

        df[dim] = codes
        n_ok = sum(c is not None for c in codes)
        print(f"{dim} : {n_ok}/{len(textes)} codés", flush=True)

        # Sauvegarde intermediaire apres chaque dimension.
        df.to_csv(chemin_shard(shard_id), index=False, encoding="utf-8-sig")

    print(f"shard {shard_id} terminé -> {chemin_shard(shard_id)}", flush=True)


# ---------------------------------------------------------------------------
# 6. MODE ORCHESTRATEUR — lance et surveille les N workers
# ---------------------------------------------------------------------------
def _relais_sortie(proc, prefixe):
    """Recopie la sortie d'un sous-processus dans la console PyCharm, prefixee
    par le numero de shard, pour suivre les 4 GPU dans un seul flux."""
    for ligne in proc.stdout:
        print(f"{prefixe} {ligne.rstrip()}", flush=True)


def run_orchestrateur():
    df_total = charger_corpus()
    n = len(df_total)
    bornes = bornes_shards(n, N_SHARDS)

    gpus = [g.strip() for g in GPU_IDS.split(",") if g.strip()] or [str(k) for k in range(N_SHARDS)]
    if len(gpus) != N_SHARDS:
        raise SystemExit(f"GPU_IDS={GPU_IDS!r} ne fournit pas {N_SHARDS} GPU.")

    print(f"{n} verbatims -> {N_SHARDS} shards : "
          + ", ".join(f"GPU {gpus[k]}={b - a}" for k, (a, b) in enumerate(bornes)),
          flush=True)

    procs, threads = [], []
    for k in range(N_SHARDS):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus[k]   # le worker ne verra qu'un GPU
        env["SHARD_ID"] = str(k)
        env["N_SHARDS"] = str(N_SHARDS)
        env["INPUT_PATH"] = INPUT_PATH
        env["OUTPUT_PATH"] = OUTPUT_PATH
        env["LIMIT"] = str(LIMIT)
        env["GPU_MEM_UTIL"] = str(GPU_MEM_UTIL)
        env["MAX_MODEL_LEN"] = str(MAX_MODEL_LEN)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        p = subprocess.Popen(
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
        procs.append(p)
        t = threading.Thread(target=_relais_sortie, args=(p, f"[shard {k}]"), daemon=True)
        t.start()
        threads.append(t)

    codes_retour = []
    try:
        for p in procs:
            codes_retour.append(p.wait())
    except KeyboardInterrupt:
        print("Interruption : arrêt des shards…", flush=True)
        for p in procs:
            p.terminate()
        raise
    for t in threads:
        t.join(timeout=5)

    echecs = [k for k, c in enumerate(codes_retour) if c != 0]
    if echecs:
        raise SystemExit(
            f"Shards en échec : {echecs} (codes {codes_retour}). "
            f"Sortie finale NON écrite ; les shards réussis restent sur disque."
        )

    fusionner()


def fusionner():
    """Recolle les tranches dans l'ordre d'origine et ecrit OUTPUT_PATH."""
    morceaux = []
    for k in range(N_SHARDS):
        chemin = chemin_shard(k)
        if not os.path.exists(chemin):
            raise SystemExit(f"Fichier de shard manquant : {chemin}")
        morceaux.append(pd.read_csv(chemin))

    df = pd.concat(morceaux, ignore_index=True)
    if "_ordre" in df.columns:
        df = df.sort_values("_ordre").drop(columns=["_ordre"]).reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nFusion : {len(df)} lignes -> {OUTPUT_PATH}", flush=True)
    for tache in TACHES:
        dim = tache["dim"]
        if dim in df.columns:
            print(f"  {dim} : {df[dim].notna().sum()}/{len(df)} codés", flush=True)


# ---------------------------------------------------------------------------
# 7. POINT D'ENTREE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if SHARD_ID is None:
        run_orchestrateur()
    else:
        run_worker(int(SHARD_ID))
