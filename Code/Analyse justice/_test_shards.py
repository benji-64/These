"""
JDMA — codage du sentiment de justice.

EXECUTION DATA-PARALLELE SUR 4 GPU
----------------------------------
Le script se lance en un seul clic (PyCharm : Run). Il fonctionne en deux modes,
choisis automatiquement selon la variable d'environnement SHARD_ID :

  * SHARD_ID absent  -> mode ORCHESTRATEUR
        Lit le CSV, le decoupe en N_SHARDS tranches contiguës (10000 / 4 = 2500),
        relance N_SHARDS fois CE MEME fichier en sous-processus, chacun avec
        CUDA_VISIBLE_DEVICES=k, puis fusionne les sorties partielles.

  * SHARD_ID = k     -> mode WORKER
        Ne voit qu'un seul GPU, charge le modele dessus (tensor_parallel_size=1)
        et ne traite que la tranche k. Ecrit JDMA_justice_10000.shard0.csv, etc.

Pourquoi data-parallele plutot que tensor-parallele ?
    tensor_parallel_size=4 fait collaborer les 4 GPU sur un seul modele : il y a
    une synchronisation (all-reduce) a chaque couche. Ici le modele tient sur un
    seul GPU de 80 Go, donc 4 repliques independantes eliminent toute
    communication inter-GPU et donnent un debit nettement superieur.
"""

import json
import os
import re
import subprocess
import sys
import threading

import pandas as pd
_DIM=[None]

# ---------------------------------------------------------------------------
# 0. REPERTOIRE DE TRAVAIL
# ---------------------------------------------------------------------------
# PyCharm ne lance pas forcement le script depuis son propre dossier. On force
# le repertoire courant sur celui du script pour que les chemins relatifs
# (INPUT_PATH, OUTPUT_PATH) resolvent toujours correctement.
SCRIPT_PATH = os.path.abspath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_PATH)
os.chdir(SCRIPT_DIR)

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_ID       = "google/gemma-4-26B-A4B-it"
INPUT_PATH     = os.environ.get("INPUT_PATH",  "JDMA_emotions_echantillon_10000.csv")
OUTPUT_PATH    = os.environ.get("OUTPUT_PATH", "JDMA_justice_10000.csv")
TEXT_COL       = "Description"
MAX_NEW_TOKENS = 96
MAX_CHARS      = 8000

# Parallelisme
N_SHARDS       = int(os.environ.get("N_SHARDS", "4"))     # 1 shard = 1 GPU
GPU_IDS        = os.environ.get("GPU_IDS", "")            # ex. "0,1,2,3" ; vide = 0..N-1
GPU_MEM_UTIL   = float(os.environ.get("GPU_MEM_UTIL", "0.90"))
MAX_MODEL_LEN  = int(os.environ.get("MAX_MODEL_LEN", "8192"))
LIMIT          = int(os.environ.get("LIMIT", "0"))        # 0 = tout le fichier

# Rempli automatiquement par l'orchestrateur ; None => on EST l'orchestrateur.
SHARD_ID       = os.environ.get("SHARD_ID")

# ---------------------------------------------------------------------------
# 2. LES TROIS PROMPTS
# ---------------------------------------------------------------------------
TACHES = [
    {
        "dim": "distributive",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Distributive
Un sentiment d'injustice distributive arrive lorsque le locuteur estime avoir
reçu moins, ou moins bien, que ce à quoi il a droit, ou que ce que les autres ont
reçu. C'est un jugement d'équité.
    -1 si un sentiment d'injustice distributive est exprimé
     1 si un sentiment de justice distributive est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé


""".strip(),
        "exemples": [
            ("Ma demande a été refusée alors que je remplis toutes les conditions indiquées.", -1),
            ("La démarche a été rapide et simple.", 0),
            ("Les délais d'attente sont trop longs et m'empêchent d'accéder à mes droits.", -1),
            ("Bien reçu, l'aide apportée a été parfaite.", 1),
        ],
    },
    {
        "dim": "procedurale",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Procédurale
Un sentiment d'injustice procédurale arrive lorsque le locuteur estime que les règles n'ont pas été appliquées également.
C'est un jugement de régularité.
    -1 si un sentiment d'injustice procédurale est exprimé
     1 si un sentiment de justice procédurale est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé
""".strip(),
        "exemples": [
            ("On a refusé d'examiner les justificatifs que j'avais fournis.", -1),
            ("Ma demande a été refusée, mais les critères annoncés montrent que je n'étais pas éligible.", 1),
            ("Le site a planté, impossible de finaliser.", 0),
        ],
    },
    {
        "dim": "interactionnelle",
        "system": """
Est-ce que le locuteur de ce [texte], la narration d'une expérience avec une administration,
semble manifester par son expression ou par le contenu,un sentiment d'injustice
ou au contraire la reconnaissance d'une action juste. Tu t'intéressera plus particulièrement à une forme de justice Interactionnelle
Un sentiment d'injustice interactionnelle arrive lorsque le locuteur estime ne pas avoir été traité avec le respect dû.
C'est un jugement de dignité.
    -1 si un sentiment d'injustice interactionnelle est exprimé
     1 si un sentiment de justice interactionnelle est exprimé
     0 si aucun sentiment de justice ou d'injustice n'est exprimé


""".strip(),
        "exemples": [
            ("L'agent m'a écouté avec bienveillance", 1),
            ("Le conseiller a été méprisant.", -1),
            ("La démarche a été rapide.", 0),
        ],
    },
]

VALEURS = (-1, 0, 1)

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
            try:
                v = int(data[dim])
            except (TypeError, ValueError):
                return None
            return v if v in VALEURS else None
    return None


# ---------------------------------------------------------------------------
# 4. CONSTRUCTION DES CONVERSATIONS
# ---------------------------------------------------------------------------
def build_conversation(tache, text):
    exemples = "\n".join(f"{t} --> {c}" for t, c in tache["exemples"])
    return [
        {"role": "system", "content": tache["system"] + "\n\nExemples :\n" + exemples},
        {"role": "user", "content":
            f'Texte à évaluer :\n"""{text}"""\n\n'
            "Réponds exactement dans ce format JSON :\n"
            f'{{"{tache["dim"]}": -1|0|1}}'},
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
# 5. DECOUPAGE EN SHARDS
# ---------------------------------------------------------------------------
def bornes_shards(n_lignes, n_shards):
    """Decoupe [0, n_lignes) en n_shards tranches contiguës de taille aussi
    egale que possible. 10000 / 4 -> [(0,2500),(2500,5000),(5000,7500),(7500,10000)].
    Le reste eventuel est reparti sur les premiers shards (jamais de shard vide
    tant que n_lignes >= n_shards)."""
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
    """Lecture du CSV commune a l'orchestrateur et aux workers, pour que le
    decoupage soit calcule exactement de la meme facon des deux cotes."""
    df = pd.read_csv(INPUT_PATH)
    if LIMIT:
        df = df.head(LIMIT).copy()
    return df


# ---------------------------------------------------------------------------
# 6. MODE WORKER — un seul GPU, une seule tranche
# ---------------------------------------------------------------------------
def run_worker(shard_id):
    # Import ici et pas en tete de fichier : vLLM initialise CUDA a l'import,
    # or CUDA_VISIBLE_DEVICES doit deja etre positionne. Dans le processus
    # orchestrateur, cet import ne doit jamais avoir lieu.
    class SamplingParams:
        def __init__(self, **kw): pass
    class _O:
        def __init__(self, t): self.outputs=[type("x",(),{"text":t})()]
    class LLM:
        def __init__(self, **kw): print("FAUX modele charge", flush=True)
        def chat(self, convs, sp, **kw): return [_O('{"%s": 0}' % _DIM[0]) for _ in convs]

    df_total = charger_corpus()
    debut, fin = bornes_shards(len(df_total), N_SHARDS)[shard_id]
    df = df_total.iloc[debut:fin].copy()
    df["_ordre"] = range(debut, fin)          # position d'origine, pour la fusion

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
        temperature=0.0,
        top_p=1.0,
        max_tokens=MAX_NEW_TOKENS,
    )

    textes = [("" if pd.isna(t) else str(t))[:MAX_CHARS] for t in df[TEXT_COL]]

    for tache in TACHES:
        dim = tache["dim"]
        _DIM[0] = dim
        print(f"--- {dim} ---", flush=True)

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

        # Sauvegarde intermediaire : si la 3e dimension plante, les 2 premieres
        # sont deja sur disque.
        df.to_csv(chemin_shard(shard_id), index=False, encoding="utf-8-sig")

    print(f"shard {shard_id} terminé -> {chemin_shard(shard_id)}", flush=True)


# ---------------------------------------------------------------------------
# 7. MODE ORCHESTRATEUR — lance et surveille les N workers
# ---------------------------------------------------------------------------
def _relais_sortie(proc, prefixe):
    """Recopie la sortie d'un sous-processus dans la console PyCharm, prefixee
    par le numero de shard, afin de suivre les 4 GPU dans un seul flux."""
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
# 8. POINT D'ENTREE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if SHARD_ID is None:
        run_orchestrateur()
    else:
        run_worker(int(SHARD_ID))
